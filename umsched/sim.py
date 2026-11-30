"""Discrete-event simulator driven by the SAME policy objects as the hardware runner.

Purpose: tune policy thresholds on tuning seeds and compute a memory-unconstrained upper bound
without wearing the SSD. NOT evidence about the memory cliff -- the overcommit model (kappa,
fail_rho) is a free parameter until fitted to Exp 01 ballast data.

Model: processor-sharing GPU (each of k concurrent requests runs at k**-alpha of isolated speed),
isolated prefill/decode times interpolated from results/calibration.json, memory =
resident weights + per-request (workspace + realised KV). Overcommit slows everything by
1 + kappa*max(0, rho-1), rho = used/capacity, or fails requests above fail_rho.
"""
from __future__ import annotations

import copy
import json
import os
from dataclasses import dataclass, field
from typing import Optional

import numpy as np

from .models import STACK
from .policies import ACT_GIB, WEIGHTS_GIB, Policy, State
from .worker import Request

GIB = float(1 << 30)
CAL_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "calibration.json")


@dataclass
class SimParams:
    capacity_gib: float = 6.0
    alpha: float = 1.0
    kappa: float = 0.0
    fail_rho: Optional[float] = None
    panic: bool = False             # True: rho > fail_rho crashes the whole machine (observed at b7/16K), not one request
    kvq_overhead: float = 1.0       # slowdown multiplier when KV is quantized
    load_s: dict = field(default_factory=lambda: {"router": 0.5, "extractor": 0.8, "summarizer": 1.2, "reasoner": 2.5})
    dt: float = 0.02

    @classmethod
    def from_fit(cls, capacity_gib: float, path: str | None = None, **kw) -> "SimParams":
        """Build params from results/overcommit_fit.json (written by analysis/fit_overcommit.py).
        kappa multiplies (rho - rho_star) in the fit; the simulator's slowdown is 1 + kappa*max(0, rho-1),
        so rho_star is folded in by shifting capacity down to capacity * rho_star when a knee was found."""
        fit_path = path or os.path.join(os.path.dirname(CAL_PATH), "overcommit_fit.json")
        fit = json.load(open(fit_path)) if os.path.exists(fit_path) else {}
        rho_star = fit.get("rho_star") or 1.0
        return cls(capacity_gib=capacity_gib * rho_star, kappa=fit.get("kappa", 0.0) or 0.0,
                   fail_rho=(fit["fail_rho"] / rho_star) if fit.get("fail_rho") else None, **kw)


def _curves(cal: dict):
    """Per-model isolated prefill time(n) and decode time/token(ctx) as interpolators."""
    out = {}
    for m, c in cal["models"].items():
        rows = c["raw"]
        ctxs = sorted({r["ctx"] for r in rows})
        pre = [float(np.median([r["ttft_s"] for r in rows if r["ctx"] == x])) for x in ctxs]
        dec = [float(np.median([r["dec_ms"] for r in rows if r["ctx"] == x])) / 1e3 for x in ctxs]

        def interp(xs, ys):
            xs, ys = np.array(xs, float), np.array(ys, float)
            slope = (ys[-1] - ys[-2]) / (xs[-1] - xs[-2]) if len(xs) > 1 else 0.0
            return lambda n: float(np.interp(n, xs, ys)) if n <= xs[-1] else float(ys[-1] + slope * (n - xs[-1]))
        out[m] = (interp([0] + ctxs, [0] + pre), interp(ctxs, dec))
    return out


def simulate(trace: list[Request], policy: Policy, keys: list[str], params: SimParams,
             horizon_s: float | None = None, cal: dict | None = None):
    cal = cal or json.load(open(CAL_PATH))
    pre_fn = {m: f[0] for m, f in _curves(cal).items()}
    dec_fn = {m: f[1] for m, f in _curves(cal).items()}
    reqs = sorted(copy.deepcopy(trace), key=lambda r: r.t_arrival)
    n_total, i = len(reqs), 0
    queues = {k: [] for k in keys}
    inflight: dict[str, Optional[Request]] = {k: None for k in keys}
    work: dict[int, dict] = {}                       # rid -> runtime state
    first_seen: set[int] = set()
    kv_bits_of: dict[int, int] = {}
    resident = set(policy.initial_resident(keys))
    trans: dict[str, tuple[str, float]] = {}         # model -> (action, finish_time)
    results: list[dict] = []
    timeline: list[tuple[float, float, int]] = []    # t, used_gib, n_inflight
    t, dt = 0.0, params.dt
    horizon = horizon_s or (max((r.t_arrival for r in reqs), default=0) * 6 + 120)
    cap = params.capacity_gib * GIB

    def kv_tokens(r: Request, w: dict) -> int:
        n = r.n_prompt if w["phase"] == "prefill" else r.n_prompt + w["gen"]
        if w["phase"] == "prefill":
            n = int(r.n_prompt * min(1.0, w["done"] / max(1e-9, w["need"])))
        return min(n, r.max_kv_size) if r.max_kv_size else n

    def used_bytes() -> float:
        u = sum(WEIGHTS_GIB[m] for m in resident) * GIB
        for m, r in inflight.items():
            if r is not None:
                bits = r.kv_bits or 16
                u += ACT_GIB[m] * GIB + kv_tokens(r, work[r.rid]) * STACK[m].kv_bytes_per_token(bits)
        return u

    while len(results) < n_total and t < horizon:
        while i < n_total and reqs[i].t_arrival <= t:
            queues[reqs[i].model].append(reqs[i]); i += 1
        for m, (act, fin) in list(trans.items()):
            if t >= fin:
                (resident.add if act == "load" else resident.discard)(m); del trans[m]
        u = used_bytes()
        st = State(now=t, queues={k: list(q) for k, q in queues.items()}, inflight=dict(inflight),
                   first_seen=first_seen, avail=max(0.0, cap - u), pressure=2 if u > 0.9 * cap else 1,
                   swapout_rate=0.0, kv_bits_of=kv_bits_of, resident=set(resident), transitioning=set(trans),
                   wired=max(0.0, 14.9 * GIB - cap) + u)
        for act, m in policy.control(st):
            if m in trans:
                continue
            if act == "load" and m not in resident:
                trans[m] = ("load", t + params.load_s[m])
            elif act == "unload" and m in resident and inflight[m] is None:
                trans[m] = ("unload", t)
        st.resident, st.transitioning = set(resident), set(trans)
        for r in policy.shed(st):
            if r in queues[r.model]:
                queues[r.model].remove(r)
                results.append(dict(rid=r.rid, model=r.model, n_prompt=r.n_prompt, t_arrival=r.t_arrival,
                                    t_start=0.0, t_first=0.0, t_end=t, tok_t=[], error="shed",
                                    kv_bits=None, max_kv_size=None, n_gen_done=0))
        st.queues = {k: list(q) for k, q in queues.items()}
        for r in policy.select(st):
            if inflight[r.model] is None and queues[r.model] and queues[r.model][0] is r and r.model in resident:
                queues[r.model].pop(0)
                inflight[r.model] = r
                kv_bits_of.setdefault(r.rid, r.kv_bits or 16)
                work[r.rid] = dict(phase="prefill", done=0.0, need=pre_fn[r.model](r.n_prompt), gen=0,
                                   dec_acc=0.0, t_start=t, t_first=0.0, tok_t=[])
        # ---- advance running requests one tick ----
        active = [r for r in inflight.values() if r is not None]
        u = used_bytes()
        rho = u / cap
        timeline.append((t, u / GIB, len(active)))
        if params.panic and params.fail_rho and rho > params.fail_rho and active:
            crashed_at = t
            for q in queues.values():
                for r in q:
                    results.append(dict(rid=r.rid, model=r.model, n_prompt=r.n_prompt, t_arrival=r.t_arrival, t_start=0.0,
                                        t_first=0.0, t_end=t, tok_t=[], error="panic", kv_bits=None, max_kv_size=None, n_gen_done=0))
            for r in active:
                w = work.pop(r.rid)
                results.append(dict(rid=r.rid, model=r.model, n_prompt=r.n_prompt, t_arrival=r.t_arrival, t_start=w["t_start"],
                                    t_first=w["t_first"], t_end=t, tok_t=w["tok_t"], error="panic", kv_bits=r.kv_bits,
                                    max_kv_size=r.max_kv_size, n_gen_done=w["gen"]))
            for r in reqs[i:]:                      # requests that would have arrived after the crash are lost too
                results.append(dict(rid=r.rid, model=r.model, n_prompt=r.n_prompt, t_arrival=r.t_arrival, t_start=0.0,
                                    t_first=0.0, t_end=t, tok_t=[], error="panic", kv_bits=None, max_kv_size=None, n_gen_done=0))
            break
        if params.fail_rho and not params.panic and rho > params.fail_rho and active:
            v = max(active, key=lambda r: r.n_prompt)
            w = work.pop(v.rid)
            inflight[v.model] = None
            results.append(dict(rid=v.rid, model=v.model, n_prompt=v.n_prompt, t_arrival=v.t_arrival,
                                t_start=w["t_start"], t_first=w["t_first"], t_end=t, tok_t=w["tok_t"],
                                error="oom_sim", kv_bits=v.kv_bits, max_kv_size=v.max_kv_size, n_gen_done=w["gen"]))
            active.remove(v)
        if active:
            slow = 1.0 + params.kappa * max(0.0, rho - 1.0)
            for r in list(active):
                w = work[r.rid]
                speed = (len(active) ** -params.alpha) / slow / (params.kvq_overhead if r.kv_bits else 1.0)
                adv = dt * speed
                if w["phase"] == "prefill":
                    w["done"] += adv
                    if w["done"] >= w["need"]:
                        w["phase"], w["t_first"] = "decode", t + dt
                        w["gen"] = 1; w["tok_t"].append(t + dt); first_seen.add(r.rid)
                else:
                    w["dec_acc"] += adv
                    per = dec_fn[r.model](r.n_prompt + w["gen"])
                    while w["dec_acc"] >= per and w["gen"] < r.n_gen:
                        w["dec_acc"] -= per; w["gen"] += 1; w["tok_t"].append(t + dt)
                if w["phase"] == "decode" and w["gen"] >= r.n_gen:
                    results.append(dict(rid=r.rid, model=r.model, n_prompt=r.n_prompt, t_arrival=r.t_arrival,
                                        t_start=w["t_start"], t_first=w["t_first"], t_end=t + dt, tok_t=w["tok_t"],
                                        error="", kv_bits=r.kv_bits, max_kv_size=r.max_kv_size, n_gen_done=w["gen"]))
                    inflight[r.model] = None
                    del work[r.rid]
        t += dt
    return results, timeline
