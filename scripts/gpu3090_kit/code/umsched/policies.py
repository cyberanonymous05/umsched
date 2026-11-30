"""Scheduling policies. A policy sees queues + live host telemetry and decides which queued
request to dispatch to which idle model worker, and with which KV precision.

All policies are pure functions of `State`, so they are unit-testable without hardware.
"""
from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from typing import Optional

from .models import STACK
from .worker import Request

GIB = float(1 << 30)

# TTFT service-level objectives per model role (seconds); deadline = arrival + SLO.
SLO_TTFT_S = {"router": 0.5, "extractor": 2.0, "summarizer": 3.0, "reasoner": 5.0}

# Measured per-model calibration (experiments/exp00_calibrate.py); placeholders if absent.
_CAL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "calibration.json")
try:
    _CAL = json.load(open(_CAL_PATH))["models"]
except (OSError, KeyError, ValueError):
    _CAL = {}
ACT_GIB = {m: (_CAL[m]["workspace_gb"] if m in _CAL else d)
           for m, d in {"router": 0.05, "extractor": 0.08, "summarizer": 0.12, "reasoner": 0.20}.items()}
PREFILL_TPS = {m: _CAL[m]["prefill_tps"] for m in _CAL}
SLO_K = 3.0   # TTFT must be within SLO_K x the isolated prefill time (floor: SLO_TTFT_S)


def slo_for(req: Request) -> float:
    """Per-request TTFT objective (s): max(role floor, SLO_K x isolated prefill time)."""
    floor = SLO_TTFT_S[req.model]
    tps = PREFILL_TPS.get(req.model)
    return floor if not tps else max(floor, SLO_K * req.n_prompt / tps)


def est_bytes(req: Request, bits: int) -> float:
    spec = STACK[req.model]
    kv = (req.n_prompt + req.n_gen) * spec.kv_bytes_per_token(bits)
    return kv + ACT_GIB[req.model] * GIB


@dataclass
class State:
    now: float
    queues: dict[str, list[Request]]
    inflight: dict[str, Optional[Request]]      # None = worker idle
    first_seen: set[int]                        # rids that already produced a token
    avail: float                                # bytes, live
    pressure: int = 1                           # 1 normal, 2 warn, 4 critical
    swapout_rate: float = 0.0                   # pages/s over the last ~2 s
    kv_bits_of: dict[int, int] = field(default_factory=dict)  # rid -> bits it was admitted at
    resident: Optional[set] = None              # None = every model resident (static stacks)
    wired: Optional[float] = None               # bytes of wired memory (GPU buffers + ballast + kernel); None = unknown
    transitioning: set = field(default_factory=set)  # models currently loading/unloading

    def is_ready(self, m: str) -> bool:
        return (self.resident is None or m in self.resident) and m not in self.transitioning

    def idle_models(self) -> list[str]:
        return [m for m, r in self.inflight.items()
                if r is None and self.queues.get(m) and self.is_ready(m)]

    def n_inflight(self) -> int:
        return sum(r is not None for r in self.inflight.values())


def deadline(req: Request) -> float:
    return req.t_arrival + slo_for(req)


class Policy:
    name = "base"

    def select(self, st: State) -> list[Request]:
        raise NotImplementedError

    def shed(self, st: State) -> list[Request]:
        return []

    def control(self, st: State) -> list[tuple[str, str]]:
        """Residency actions: [("load"|"unload", model)]. Static policies never change residency."""
        return []

    def initial_resident(self, models: list[str]) -> set:
        return set(models)


class Unmanaged(Policy):
    """Naive deployment: every request goes straight to its model's worker, full-precision KV."""
    name = "unmanaged"

    def select(self, st: State) -> list[Request]:
        return [st.queues[m][0] for m in st.idle_models()]


@dataclass
class FixedKV(Policy):
    """Unmanaged + one global KV precision for every request (typical 'just quantize the cache' fix)."""
    bits: int = 8

    @property
    def name(self) -> str:  # type: ignore[override]
        return f"fixedkv{self.bits}"

    def select(self, st: State) -> list[Request]:
        out = [st.queues[m][0] for m in st.idle_models()]
        for r in out:
            r.kv_bits = self.bits
        return out


@dataclass
class GlobalCap(Policy):
    """Earliest-deadline-first with at most `k` requests in flight across all models."""
    k: int = 2

    @property
    def name(self) -> str:  # type: ignore[override]
        return f"edf_cap{self.k}"

    def select(self, st: State) -> list[Request]:
        room = self.k - st.n_inflight()
        if room <= 0:
            return []
        heads = sorted((st.queues[m][0] for m in st.idle_models()), key=deadline)
        return heads[:room]


@dataclass
class PressureAware(Policy):
    """Memory-pressure-aware admission control with KV precision downshift (the proposed policy).

    A queued head request is admitted at the highest precision in `ladder` whose predicted
    footprint fits the live headroom:
        headroom = avail - margin - committed
    where `committed` is the not-yet-materialised footprint of in-flight requests (before their
    first token the whole predicted footprint is outstanding; afterwards only decode growth).
    Requests that cannot fit even at the lowest precision wait, up to `max_wait_frac` of their
    SLO, then are admitted anyway at the lowest precision if nothing is in flight (liveness) or
    shed when `shed_after_s` is exceeded.
    """
    margin_gib: float = 0.75
    # 4-bit KV rung removed: exp04 shows dNLL > 0.05 on every model measured (Qwen3 collapses).
    ladder: tuple = (16, 8)
    k_max: int = 3
    shed_after_s: float = 30.0
    pressure_margin_gib: float = 1.0   # extra margin while the OS reports warn/critical or swapping
    overdue_admit: bool = False        # once a request's TTFT deadline has passed, stop deferring it
    proactive_q: Optional[float] = None  # if est(16-bit) exceeds this fraction of headroom, prefer 8-bit even when 16 fits
    name = "pressure_aware"

    def _committed(self, st: State) -> float:
        tot = 0.0
        for m, r in st.inflight.items():
            if r is None:
                continue
            bits = st.kv_bits_of.get(r.rid, 16)
            if r.rid in st.first_seen:
                tot += r.n_gen * STACK[m].kv_bytes_per_token(bits)
            else:
                tot += est_bytes(r, bits)
        return tot

    def _headroom(self, st: State) -> float:
        extra = self.pressure_margin_gib if (st.pressure >= 2 or st.swapout_rate > 0) else 0.0
        return st.avail - (self.margin_gib + extra) * GIB - self._committed(st)

    def select(self, st: State) -> list[Request]:
        out: list[Request] = []
        head_room = self._headroom(st)
        n_fly = st.n_inflight()
        for r in sorted((st.queues[m][0] for m in st.idle_models()), key=deadline):
            if n_fly + len(out) >= self.k_max:
                break
            chosen = None
            for bits in self.ladder:
                if est_bytes(r, bits) <= head_room:
                    chosen = bits
                    break
            if (chosen == 16 and self.proactive_q is not None and 8 in self.ladder
                    and est_bytes(r, 16) > self.proactive_q * head_room):
                chosen = 8
            if chosen is None:
                # liveness: nothing in flight and nothing admitted -> run at lowest precision
                if n_fly + len(out) == 0 or (self.overdue_admit and st.now > deadline(r)):
                    chosen = self.ladder[-1]
                else:
                    continue
            r.kv_bits = None if chosen == 16 else chosen
            st.kv_bits_of[r.rid] = chosen
            head_room -= est_bytes(r, chosen)
            out.append(r)
        return out

    def shed(self, st: State) -> list[Request]:
        return [q[0] for q in st.queues.values()
                if q and st.now - q[0].t_arrival > self.shed_after_s]


@dataclass
class WiredAware(PressureAware):
    """Post-hoc EXPLORATORY variant: gate on wired-memory headroom instead of 'available' RAM.
    The kernel panic correlated with wired memory (~14.9 of 16 GiB) while 'available' is polluted by
    compressible pages of other apps. headroom = w_cap - wired_now - committed. w_cap is set from evidence,
    not tuned: highest wired level survived = 14.81 GiB, panic dump = ~14.9 GiB -> default 14.5 GiB."""
    w_cap_gib: float = 14.5
    name = "pa_wired"

    def _headroom(self, st: State) -> float:
        if st.wired is None:
            return super()._headroom(st)
        return self.w_cap_gib * GIB - st.wired - self._committed(st)



@dataclass
class PressureAwareCorrected(WiredAware):
    """Controller with its two known defects corrected (Amendment 35; written before any run):
    (a) the footprint estimate for 8-bit KV no longer halves the KV bytes (which is wrong for peak memory at the default chunk): an 8-bit admission is made with a
        256-token prefill chunk and estimated at 0.8 x the 16-bit footprint (measured: peak 21-34% below 16-bit at chunk 256), and
    (b) the gating signal is the measured wired-memory headroom (w_cap - wired - committed), not the OS 'available' memory; w_cap is the safety-gate ceiling of 13 GiB, not tuned.
    Everything else is the frozen controller (margin -0.2 GiB, k_max 3, overdue admission, proactive 8-bit at 0.8 of headroom)."""
    w_cap_gib: float = 13.0
    margin_gib: float = -0.2
    pressure_margin_gib: float = 0.0
    k_max: int = 3
    overdue_admit: bool = True
    proactive_q: Optional[float] = 0.8
    name = "pa_corrected"

    @staticmethod
    def _est(r: Request, bits: int) -> float:
        return est_bytes(r, 16) * (0.8 if bits == 8 else 1.0)

    def _committed(self, st: State) -> float:
        tot = 0.0
        for m, r in st.inflight.items():
            if r is None:
                continue
            bits = st.kv_bits_of.get(r.rid, 16)
            tot += r.n_gen * STACK[m].kv_bytes_per_token(bits) if r.rid in st.first_seen else self._est(r, bits)
        return tot

    def select(self, st: State) -> list[Request]:
        out: list[Request] = []
        head_room = self._headroom(st)
        n_fly = st.n_inflight()
        for r in sorted((st.queues[m][0] for m in st.idle_models()), key=deadline):
            if n_fly + len(out) >= self.k_max:
                break
            chosen = None
            for bits in self.ladder:
                if self._est(r, bits) <= head_room:
                    chosen = bits
                    break
            if chosen == 16 and self.proactive_q is not None and 8 in self.ladder and self._est(r, 16) > self.proactive_q * head_room:
                chosen = 8
            if chosen is None:
                if n_fly + len(out) == 0 or (self.overdue_admit and st.now > deadline(r)):
                    chosen = self.ladder[-1]
                else:
                    continue
            r.kv_bits = None if chosen == 16 else chosen
            r.prefill_step = 256 if chosen == 8 else None
            st.kv_bits_of[r.rid] = chosen
            head_room -= self._est(r, chosen)
            out.append(r)
        return out

WEIGHTS_GIB = {m: (_CAL[m]["weights_gb"] if m in _CAL else 1.0) for m in ("router", "extractor", "summarizer", "reasoner")}


@dataclass
class Window(Policy):
    """StreamingLLM-style baseline: every request uses a rotating KV window (attention sinks, keep=4).
    Cheap and bounded, but silently drops context -> requests longer than `n` are 'truncated'."""
    n: int = 4096

    @property
    def name(self) -> str:  # type: ignore[override]
        return f"window{self.n}"

    def select(self, st: State) -> list[Request]:
        out = [st.queues[m][0] for m in st.idle_models()]
        for r in out:
            if r.n_prompt + r.n_gen > self.n:
                r.max_kv_size = self.n
        return out


@dataclass
class StaticPartition(Policy):
    """Equal static split of a fixed KV budget across models (classic partitioning baseline).
    A request that exceeds its model's share gets a rotating window sized to the share."""
    kv_budget_gib: float = 2.0
    models: tuple = ("router", "extractor", "summarizer", "reasoner")
    name = "static_partition"

    def select(self, st: State) -> list[Request]:
        share = self.kv_budget_gib * GIB / len(self.models)
        out = [st.queues[m][0] for m in st.idle_models()]
        for r in out:
            cap = int(share / STACK[r.model].kv_bytes_per_token(16))
            if r.n_prompt + r.n_gen > cap:
                r.max_kv_size = max(64, cap)
        return out


@dataclass
class LoadOnDemand(Policy):
    """Keep only a weight budget resident; load a model when it has queued work (LRU eviction).
    The 'Ollama-style' alternative: low steady memory, pays model-load latency on switches."""
    weight_budget_gib: float = 2.6
    name = "load_on_demand"
    _last_used: dict = field(default_factory=dict)

    def initial_resident(self, models: list[str]) -> set:
        return set()

    def control(self, st: State) -> list[tuple[str, str]]:
        res = set(st.resident or set())
        acts: list[tuple[str, str]] = []
        for m in sorted((m for m, q in st.queues.items() if q and m not in res and m not in st.transitioning),
                        key=lambda m: st.queues[m][0].t_arrival):
            need = WEIGHTS_GIB[m]
            used = sum(WEIGHTS_GIB[x] for x in res | st.transitioning)
            lru = sorted((x for x in res if st.inflight.get(x) is None and not st.queues.get(x)),
                         key=lambda x: self._last_used.get(x, 0.0))
            freed = []
            while used + need > self.weight_budget_gib and lru:
                x = lru.pop(0)
                freed.append(x); used -= WEIGHTS_GIB[x]
            if used + need <= self.weight_budget_gib:
                acts += [("unload", x) for x in freed] + [("load", m)]
                res -= set(freed)
                res.add(m)          # reserve so a second model cannot claim the same space
        return acts

    def select(self, st: State) -> list[Request]:
        out = [st.queues[m][0] for m in st.idle_models()]
        for r in out:
            self._last_used[r.model] = st.now
        return out


@dataclass
class AdaptiveResidency(Policy):
    """Study B (PREREGISTRATION Amendment 8). Calm mode: every model resident, load on demand, never evict.
    Pressure mode: entered when the OS pressure level >= 2 or the swap-out rate exceeds `swap_rate_on` pages/s for >= `enter_s` seconds;
    left after `exit_s` seconds with neither; while in pressure mode idle models are evicted LRU-first down to `budget_gib` of weights.
    Optionally serves every request with 8-bit KV (`kv8`)."""
    budget_gib: float = 3.2
    exit_s: float = 30.0
    enter_s: float = 2.0
    swap_rate_on: float = 200.0
    kv8: bool = False
    name = "adaptive_residency"
    mode: str = "calm"
    _since_press: Optional[float] = None
    _since_calm: Optional[float] = None
    _last_used: dict = field(default_factory=dict)

    def initial_resident(self, models: list[str]) -> set:
        return set(models)

    def _update_mode(self, st: State) -> None:
        active = st.pressure >= 2 or st.swapout_rate > self.swap_rate_on
        if active:
            self._since_calm = None
            self._since_press = self._since_press if self._since_press is not None else st.now
            if self.mode == "calm" and st.now - self._since_press >= self.enter_s:
                self.mode = "pressure"
        else:
            self._since_press = None
            self._since_calm = self._since_calm if self._since_calm is not None else st.now
            if self.mode == "pressure" and st.now - self._since_calm >= self.exit_s:
                self.mode = "calm"

    def control(self, st: State) -> list[tuple[str, str]]:
        self._update_mode(st)
        res = set(st.resident if st.resident is not None else WEIGHTS_GIB)
        acts: list[tuple[str, str]] = []
        budget = float("inf") if self.mode == "calm" else self.budget_gib
        for m in sorted((m for m, q in st.queues.items() if q and m not in res and m not in st.transitioning),
                        key=lambda m: st.queues[m][0].t_arrival):
            need = WEIGHTS_GIB[m]
            used = sum(WEIGHTS_GIB[x] for x in res | st.transitioning)
            lru = sorted((x for x in res if st.inflight.get(x) is None and not st.queues.get(x)),
                         key=lambda x: self._last_used.get(x, 0.0))
            freed = []
            while used + need > budget and lru:
                x = lru.pop(0)
                freed.append(x); used -= WEIGHTS_GIB[x]
            if used + need <= budget:
                acts += [("unload", x) for x in freed] + [("load", m)]
                res -= set(freed); res.add(m)
        if self.mode == "pressure":                      # also shed idle models proactively down to the budget
            used = sum(WEIGHTS_GIB[x] for x in res | st.transitioning)
            lru = sorted((x for x in res if st.inflight.get(x) is None and not st.queues.get(x)
                          and x not in st.transitioning and ("unload", x) not in acts),
                         key=lambda x: self._last_used.get(x, 0.0))
            while used > self.budget_gib and lru:
                x = lru.pop(0)
                acts.append(("unload", x)); used -= WEIGHTS_GIB[x]
        return acts

    def select(self, st: State) -> list[Request]:
        out = [st.queues[m][0] for m in st.idle_models()]
        for r in out:
            self._last_used[r.model] = st.now
            if self.kv8:
                r.kv_bits = 8
        return out


POLICIES = {
    "idle": lambda: Unmanaged(),      # control: victim only, no model stack (handled in exp03)
    "unmanaged": lambda: Unmanaged(),
    "fixedkv8": lambda: FixedKV(8),
    "fixedkv4": lambda: FixedKV(4),
    "edf_cap2": lambda: GlobalCap(2),
    "pressure_aware": lambda: PressureAware(),
    # variants evaluated on TUNING seeds only; the one carried to held-out seeds is fixed in PREREGISTRATION.md
    "ar_b3.2_x30": lambda: AdaptiveResidency(budget_gib=3.2, exit_s=30.0),
    "ar_b3.2_x10": lambda: AdaptiveResidency(budget_gib=3.2, exit_s=10.0),
    "ar_b2.8_x30": lambda: AdaptiveResidency(budget_gib=2.8, exit_s=30.0),
    "ar_b2.8_x10": lambda: AdaptiveResidency(budget_gib=2.8, exit_s=10.0),
    "ar_b3.6_x30": lambda: AdaptiveResidency(budget_gib=3.6, exit_s=30.0),
    "ar_b3.6_x10": lambda: AdaptiveResidency(budget_gib=3.6, exit_s=10.0),
    "pa_wired": lambda: WiredAware(k_max=3, overdue_admit=True, margin_gib=0.0, pressure_margin_gib=0.0),
    "pa_wired_14": lambda: WiredAware(k_max=3, overdue_admit=True, margin_gib=0.0, pressure_margin_gib=0.0, w_cap_gib=14.0),
    "pa_overdue": lambda: PressureAware(overdue_admit=True),
    "pa_overdue_m50": lambda: PressureAware(overdue_admit=True, margin_gib=0.5),
    "pa_overdue_m25": lambda: PressureAware(overdue_admit=True, margin_gib=0.25),
    "pa_overdue_m50_k4": lambda: PressureAware(overdue_admit=True, margin_gib=0.5, k_max=4),
    "window4096": lambda: Window(4096),
    "static_partition": lambda: StaticPartition(),
    "load_on_demand": lambda: LoadOnDemand(),
    # residency-budget sweep (exploratory, new seeds): resident weight budget in GiB
    "lod_2.4": lambda: LoadOnDemand(weight_budget_gib=2.4),
    "lod_2.8": lambda: LoadOnDemand(weight_budget_gib=2.8),
    "lod_3.2": lambda: LoadOnDemand(weight_budget_gib=3.2),
    "lod_3.6": lambda: LoadOnDemand(weight_budget_gib=3.6),
}


def make_pa(margin_gib=0.75, k_max=3, overdue=False, proactive=None) -> PressureAware:
    return PressureAware(margin_gib=margin_gib, k_max=k_max, overdue_admit=overdue, proactive_q=proactive)


def _tuned() -> Policy:
    """The variant chosen on tuning seeds (analysis/select_variant.py). Falls back to the default controller."""
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "selected_variant.json")
    try:
        sel = json.load(open(path))
        if "params" in sel:
            return make_pa(**sel["params"])
        name = sel["selected"]
    except (OSError, KeyError, ValueError):
        name = "pressure_aware"
    return POLICIES[name]()


POLICIES["pressure_aware_tuned"] = _tuned
POLICIES["pa_corrected"] = lambda: PressureAwareCorrected()


def _ar_tuned(kv8: bool = False) -> Policy:
    """Frozen Study-B governor (results/selected_variant_ar.frozen.json); falls back to the default if absent."""
    path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "selected_variant_ar.frozen.json")
    try:
        p = json.load(open(path))["params"]
    except (OSError, KeyError, ValueError):
        p = {}
    return AdaptiveResidency(kv8=kv8, **p)


POLICIES["ar_tuned"] = lambda: _ar_tuned(False)
POLICIES["ar_tuned_kv8"] = lambda: _ar_tuned(True)
