import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from umsched import sysmon
from umsched.models import STACK
from umsched import workload
from umsched.workload import DEFAULT_STREAMS, make_trace

needs_azure = pytest.mark.skipif(not os.path.exists(os.path.join(workload.AZURE_DIR, "AzureLLMInferenceTrace_conv.csv")), reason="Azure trace dataset not included (third-party; see README)")


def test_trace_deterministic_and_sorted():
    a = make_trace(DEFAULT_STREAMS, 120, seed=7)
    b = make_trace(DEFAULT_STREAMS, 120, seed=7)
    assert [(r.model, r.n_prompt, r.n_gen, round(r.t_arrival, 6)) for r in a] == \
           [(r.model, r.n_prompt, r.n_gen, round(r.t_arrival, 6)) for r in b]
    assert all(x.t_arrival <= y.t_arrival for x, y in zip(a, a[1:]))
    assert {r.model for r in a} == {s.model for s in DEFAULT_STREAMS}


def test_bursty_preserves_mean_rate():
    flat = make_trace(DEFAULT_STREAMS, 3000, seed=1)
    burst = make_trace(DEFAULT_STREAMS, 3000, seed=1, burst_on_s=10, burst_off_s=30)
    assert abs(len(burst) - len(flat)) / len(flat) < 0.12


@pytest.mark.skipif(sys.platform != "darwin", reason="vm_stat is a macOS tool")
def test_vm_stat_parses():
    v = sysmon.vm_stat()
    assert v["free"] > 0 and v["wired"] > 0 and "comp_occupied" in v


def test_kv_formula_matches_configs():
    from huggingface_hub import try_to_load_from_cache
    for k, spec in STACK.items():
        p = os.path.join(spec.resolve(), "config.json")
        if not os.path.exists(p):
            p = try_to_load_from_cache(spec.repo, "config.json")
        if not p or not isinstance(p, str):
            continue  # not downloaded yet
        c = json.load(open(p))
        hd = c.get("head_dim") or c["hidden_size"] // c["num_attention_heads"]
        assert (c["num_hidden_layers"], c["num_key_value_heads"], hd) == (spec.layers, spec.kv_heads, spec.head_dim), k


# ---- policy logic (pure, no hardware) ----
from umsched.policies import GlobalCap, PressureAware, State, Unmanaged, est_bytes  # noqa: E402
from umsched.worker import Request  # noqa: E402

GB = float(1 << 30)


def _state(queues, avail_gib, inflight=None, first=None, pressure=1, swap=0.0):
    models = ["router", "extractor", "summarizer", "reasoner"]
    return State(now=100.0, queues=queues, inflight={m: (inflight or {}).get(m) for m in models},
                 first_seen=set(first or []), avail=avail_gib * GB, pressure=pressure, swapout_rate=swap)


def _req(rid, model, n_p, n_g=64, t=99.0):
    return Request(rid=rid, model=model, n_prompt=n_p, n_gen=n_g, t_arrival=t)


def test_unmanaged_dispatches_all_idle_heads():
    q = {"router": [_req(1, "router", 100)], "reasoner": [_req(2, "reasoner", 4000)]}
    assert {r.rid for r in Unmanaged().select(_state(q, 6))} == {1, 2}


def test_edf_cap_picks_earliest_deadline():
    q = {"reasoner": [_req(1, "reasoner", 100, t=99.0)],      # deadline 104
         "router": [_req(2, "router", 100, t=99.0)]}           # deadline 99.5
    assert [r.rid for r in GlobalCap(1).select(_state(q, 6))] == [2]


def test_pressure_aware_downshifts_kv_when_tight():
    r = _req(1, "reasoner", 12000, 256)
    need16, need8 = est_bytes(r, 16) / GB, est_bytes(r, 8) / GB
    assert need8 < need16
    avail = 0.75 + (need16 + need8) / 2          # fits at 8 bit, not at 16
    out = PressureAware().select(_state({"reasoner": [r]}, avail))
    assert len(out) == 1 and out[0].kv_bits == 8


def test_pressure_aware_full_precision_when_roomy():
    r = _req(1, "reasoner", 2000)
    out = PressureAware().select(_state({"reasoner": [r]}, 8))
    assert out[0].kv_bits is None


def test_pressure_aware_defers_when_nothing_fits_and_busy():
    big = _req(1, "reasoner", 16000, 512)
    busy = {"summarizer": _req(9, "summarizer", 3000)}
    st = _state({"reasoner": [big]}, 1.0, inflight=busy)
    assert PressureAware().select(st) == []


def test_pressure_aware_liveness_when_idle():
    big = _req(1, "reasoner", 16000, 512)
    out = PressureAware().select(_state({"reasoner": [big]}, 0.2))
    assert len(out) == 1 and out[0].kv_bits == 8


def test_pressure_aware_counts_committed_inflight():
    a = _req(9, "reasoner", 8000)                      # in flight, no first token yet
    b = _req(1, "summarizer", 6000)
    avail = 0.75 + est_bytes(b, 16) / GB + 0.3         # b fits alone at 16 bit
    alone = PressureAware().select(_state({"summarizer": [b]}, avail))
    assert len(alone) == 1 and alone[0].kv_bits is None
    b2 = _req(1, "summarizer", 6000)
    busy = _state({"summarizer": [b2]}, avail, inflight={"reasoner": a})
    assert PressureAware().select(busy) == []          # a's outstanding footprint blocks b
    after_first = _state({"summarizer": [_req(1, "summarizer", 6000)]}, avail,
                         inflight={"reasoner": a}, first=[9])
    assert len(PressureAware().select(after_first)) == 1   # once a has its first token, room frees up


def test_swap_activity_raises_margin():
    r = _req(1, "reasoner", 4000)
    need = est_bytes(r, 16) / GB
    avail = 0.75 + need + 0.3                      # fits only if no extra margin
    assert PressureAware().select(_state({"reasoner": [r]}, avail))[0].kv_bits is None
    out = PressureAware().select(_state({"reasoner": [_req(1, "reasoner", 4000)]}, avail, swap=500.0))
    assert out and out[0].kv_bits == 8


@needs_azure
def test_azure_trace_rate_and_caps():
    from umsched.workload import GEN_CAPS, PROMPT_CAPS, make_trace_azure
    for kind in ("conv", "code"):
        tr = make_trace_azure(kind, rate_rps=1.0, duration_s=600, seed=3)
        assert tr and all(r.t_arrival <= 600 for r in tr)
        assert all(r.n_prompt <= PROMPT_CAPS[r.model] and r.n_gen <= GEN_CAPS[r.model] for r in tr)
        assert 0.4 < len(tr) / 600 < 2.5, (kind, len(tr))      # bursty code trace may deviate
        again = make_trace_azure(kind, rate_rps=1.0, duration_s=600, seed=3)
        assert [(r.model, r.n_prompt, round(r.t_arrival, 6)) for r in tr] == [(r.model, r.n_prompt, round(r.t_arrival, 6)) for r in again]


# ---- new baselines ----
from umsched.policies import LoadOnDemand, StaticPartition, Window  # noqa: E402


def test_window_truncates_only_long_requests():
    q = {"router": [_req(1, "router", 100, 16)], "reasoner": [_req(2, "reasoner", 9000, 256)]}
    out = {r.rid: r for r in Window(4096).select(_state(q, 6))}
    assert out[1].max_kv_size is None and out[2].max_kv_size == 4096


def test_static_partition_caps_by_share():
    q = {"reasoner": [_req(1, "reasoner", 8000, 256)], "router": [_req(2, "router", 200, 16)]}
    out = {r.rid: r for r in StaticPartition(kv_budget_gib=2.0).select(_state(q, 6))}
    # reasoner share = 0.5 GiB / 147456 B/token ~ 3640 tokens < 8256 -> windowed; router fits
    assert out[1].max_kv_size and out[1].max_kv_size < 4000 and out[2].max_kv_size is None


def _lod_state(queues, resident, inflight=None, transitioning=()):
    st = _state(queues, 8, inflight=inflight)
    st.resident, st.transitioning = set(resident), set(transitioning)
    return st


def test_load_on_demand_loads_and_respects_budget():
    pol = LoadOnDemand(weight_budget_gib=2.6)
    assert pol.initial_resident(["router", "reasoner"]) == set()
    acts = pol.control(_lod_state({"reasoner": [_req(1, "reasoner", 100)]}, resident=[]))
    assert acts == [("load", "reasoner")]
    # reasoner resident (2.11) idle with empty queue; router needs 0.31 -> total 2.42 <= 2.6, no eviction
    acts = pol.control(_lod_state({"router": [_req(2, "router", 100)]}, resident=["reasoner"]))
    assert acts == [("load", "router")]
    # summarizer 0.90 would exceed budget -> must evict idle reasoner first
    acts = pol.control(_lod_state({"summarizer": [_req(3, "summarizer", 100)]}, resident=["reasoner", "router"]))
    assert ("load", "summarizer") in acts and any(a == "unload" for a, _ in acts)


def test_load_on_demand_never_evicts_busy_model():
    pol = LoadOnDemand(weight_budget_gib=2.6)
    busy = {"reasoner": _req(9, "reasoner", 100)}
    acts = pol.control(_lod_state({"summarizer": [_req(3, "summarizer", 100)]}, resident=["reasoner"], inflight=busy))
    assert acts == []                        # cannot fit without evicting a busy model -> wait


def test_not_ready_models_are_not_dispatched():
    pol = LoadOnDemand()
    st = _lod_state({"router": [_req(1, "router", 100)]}, resident=[])
    assert pol.select(st) == []
    st = _lod_state({"router": [_req(1, "router", 100)]}, resident=["router"], transitioning=["router"])
    assert pol.select(st) == []


def test_stats_paired_and_gate2():
    import numpy as np, pandas as pd
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "analysis"))
    from stats import gate2, paired_compare
    rng = np.random.default_rng(0)
    rows = []
    for seed in range(1, 9):
        for load in (1, 2):
            rows.append(dict(ballast=2, load=load, seed=seed, policy="unmanaged", slo_attain=0.55 + rng.normal(0, .02)))
            rows.append(dict(ballast=2, load=load, seed=seed, policy="pressure_aware_tuned", slo_attain=0.80 + rng.normal(0, .02)))
            rows.append(dict(ballast=0, load=load, seed=seed, policy="unmanaged", slo_attain=0.97))
            rows.append(dict(ballast=0, load=load, seed=seed, policy="pressure_aware_tuned", slo_attain=0.97))
    df = pd.DataFrame(rows)
    c = paired_compare(df[df.ballast == 2], "pressure_aware_tuned", "unmanaged", "slo_attain", by=("ballast", "load"))
    assert (c.n == 8).all() and (c.mean_diff > 0.2).all() and (c.wilcoxon_p < 0.05).all()
    g = gate2(df)
    assert g["verdict"] == "PASS" and len(g["table"]) == 1       # ballast 0 skipped: baseline already >= 90%
    few = df[df.seed <= 2]
    assert gate2(few)["verdict"] == "FAIL"                         # 4 pairs: p-value unattainable -> never a win


def test_overdue_admit_stops_deferring_late_requests():
    big = _req(1, "reasoner", 16000, 512, t=50.0)           # deadline = 50 + slo_for >> 100? check both sides
    busy = {"summarizer": _req(9, "summarizer", 3000)}
    early = _state({"reasoner": [_req(1, "reasoner", 16000, 512, t=99.9)]}, 1.0, inflight=busy)   # not overdue
    assert PressureAware(overdue_admit=True).select(early) == []
    late = _state({"reasoner": [_req(1, "reasoner", 16000, 512, t=0.0)]}, 1.0, inflight=busy)      # long overdue
    out = PressureAware(overdue_admit=True).select(late)
    assert len(out) == 1 and out[0].kv_bits == 8
    assert PressureAware(overdue_admit=False).select(late) == []


@needs_azure
def test_sim_panic_loses_everything_and_controller_avoids_it():
    from umsched.sim import SimParams, simulate
    from umsched.workload import make_trace_azure
    keys = ["router", "extractor", "summarizer", "reasoner"]
    tr = make_trace_azure("conv", 0.9, 60, seed=2)
    from umsched.policies import POLICIES
    un, _ = simulate(tr, POLICIES["unmanaged"](), keys, SimParams(capacity_gib=5.0, fail_rho=1.05, panic=True), horizon_s=300)
    assert any(r["error"] == "panic" for r in un) and len(un) == len(tr)       # crash accounted for every offered request
    pa, _ = simulate(tr, POLICIES["pressure_aware"](), keys, SimParams(capacity_gib=5.0, fail_rho=1.05, panic=True), horizon_s=900)
    assert not any(r["error"] == "panic" for r in pa)


def test_pooled_pairs_reach_significance_with_five_seeds_two_loads():
    import numpy as np, pandas as pd
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "analysis"))
    from stats import paired_pooled
    rng = np.random.default_rng(1)
    rows = [dict(ballast=4, seed=s, load=l, policy=p, slo_attain=(0.85 if p == "x" else 0.7) + rng.normal(0, .02))
            for s in range(11, 16) for l in (1, 1.5) for p in ("x", "y")]
    r = paired_pooled(pd.DataFrame(rows), "x", "y", "slo_attain")
    assert r.n_pairs.iloc[0] == 10 and r.wilcoxon_p.iloc[0] < 0.05


def test_wired_aware_gates_on_wired_not_available():
    from umsched.policies import WiredAware
    r = _req(1, "reasoner", 12000, 256)
    pol = WiredAware(k_max=3, overdue_admit=True, margin_gib=0.0, pressure_margin_gib=0.0)
    st = _state({"reasoner": [r]}, avail_gib=0.5)          # 'available' is tiny (OS compressed other apps) ...
    st.wired = 11.0 * GB                                   # ... but wired is far below the 14.5 GiB cap
    out = pol.select(st)
    assert len(out) == 1 and out[0].kv_bits is None        # admitted at full precision
    r2 = _req(2, "reasoner", 12000, 256)
    st2 = _state({"reasoner": [r2]}, avail_gib=8.0, inflight={"summarizer": _req(9, "summarizer", 3000)})
    st2.wired = 14.4 * GB                                  # wired is at the cap even though 'available' looks roomy
    assert pol.select(st2) == []                           # deferred
    st3 = _state({"reasoner": [_req(3, "reasoner", 12000, 256)]}, avail_gib=8.0)
    assert PressureAware().select(st3)[0].kv_bits is None   # wired=None -> falls back to the available-based rule


def test_policy_summary_cell_metrics_on_synthetic_cell(tmp_path):
    import json
    import numpy as np
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "analysis"))
    from policy_summary import cell_metrics
    cell = tmp_path / "b4_l1_s1_unmanaged"
    cell.mkdir()
    res = []
    for i in range(10):
        res.append(dict(rid=i, model="router", n_prompt=200, t_arrival=i * 1.0, t_first=i * 1.0 + (0.2 if i < 8 else 5.0),
                        t_end=i * 1.0 + 1.0, tok_t=[0.0] * 16, error="", kv_bits=None, max_kv_size=None, n_gen_done=16))
    json.dump(res, open(cell / "results.json", "w"))
    json.dump(dict(cell=cell.name, policy="unmanaged", ballast_gib=4.0, load=1.0, seed=1, n_requests=12, aborted=False,
                   abort_reason=""), open(cell / "meta.json", "w"))
    h = "t,avail,swap_used,pressure,free,inactive,wired,comp_occupied,comp_stored,pageins,pageouts,swapins,swapouts,compressions,decompressions\n"
    open(cell / "host.csv", "w").write(h + "0,1,0,1,0,0,0,0,0,0,0,0,0,0,0\n1,1,0,1,0,0,0,0,0,0,0,0,5,0,0\n")
    m = cell_metrics(str(cell))
    # 12 offered, 10 completed, 8 within the 0.5 s router SLO -> 8/12 (the 2 slow ones and the 2 never-completed are violations)
    assert m["offered"] == 12 and m["ok"] == 10 and abs(m["slo_attain"] - 8 / 12) < 1e-9
    assert m["swapouts"] == 5


# ---- Study B: adaptive residency ----
def _ar_state(now, resident, queues=None, pressure=1, swap=0.0, inflight=None):
    st = _state(queues or {}, 8, inflight=inflight, pressure=pressure, swap=swap)
    st.now = now
    st.resident, st.transitioning = set(resident), set()
    return st


def test_adaptive_residency_calm_never_evicts_and_loads_on_demand():
    from umsched.policies import AdaptiveResidency
    ar = AdaptiveResidency(budget_gib=2.8, exit_s=10)
    allm = ["router", "extractor", "summarizer"]
    assert ar.initial_resident(["router", "reasoner"]) == {"router", "reasoner"}
    acts = ar.control(_ar_state(10.0, allm, {"reasoner": [_req(1, "reasoner", 100, t=9.9)]}))
    assert acts == [("load", "reasoner")] and ar.mode == "calm"          # calm: load without evicting anything


def test_adaptive_residency_enters_pressure_after_enter_s_and_evicts_to_budget():
    from umsched.policies import AdaptiveResidency
    ar = AdaptiveResidency(budget_gib=2.6, exit_s=10, enter_s=2.0)
    allm = ["router", "extractor", "summarizer", "reasoner"]
    ar.control(_ar_state(10.0, allm, pressure=2))                         # pressure starts
    assert ar.mode == "calm"
    acts = ar.control(_ar_state(12.5, allm, pressure=2))                  # >= 2 s of pressure
    assert ar.mode == "pressure"
    unloads = [m for a, m in acts if a == "unload"]
    kept = set(allm) - set(unloads)
    from umsched.policies import WEIGHTS_GIB
    assert sum(WEIGHTS_GIB[m] for m in kept) <= 2.6 + 1e-9 and unloads    # evicted idle models down to the budget


def test_adaptive_residency_exits_after_calm_and_never_evicts_busy():
    from umsched.policies import AdaptiveResidency
    ar = AdaptiveResidency(budget_gib=2.0, exit_s=10, enter_s=0.0)
    allm = ["router", "extractor", "summarizer", "reasoner"]
    busy = {"reasoner": _req(9, "reasoner", 100)}
    acts = ar.control(_ar_state(1.0, allm, pressure=2, inflight=busy))
    ar.control(_ar_state(2.0, allm, pressure=2, inflight=busy))
    assert ar.mode == "pressure" and ("unload", "reasoner") not in acts
    ar.control(_ar_state(3.0, allm, pressure=1))                           # calm starts
    assert ar.mode == "pressure"
    ar.control(_ar_state(14.0, allm, pressure=1))                          # 11 s calm >= exit_s
    assert ar.mode == "calm"


def test_adaptive_residency_swap_rate_trigger_and_kv8_flag():
    from umsched.policies import AdaptiveResidency
    ar = AdaptiveResidency(budget_gib=3.0, enter_s=1.0, kv8=True)
    allm = ["router", "extractor", "summarizer", "reasoner"]
    ar.control(_ar_state(1.0, allm, swap=5000.0)); ar.control(_ar_state(2.5, allm, swap=5000.0))
    assert ar.mode == "pressure"
    sel = ar.select(_ar_state(3.0, allm, {"router": [_req(1, "router", 100)]}))
    assert sel and sel[0].kv_bits == 8


def test_second_device_planner_never_exceeds_rho_max(monkeypatch, tmp_path):
    import json as _json
    from experiments import plan_device
    class VM:  # pretend an 8 GB machine with ~5 GiB available
        total = 8 * 2**30
        available = 5.0 * 2**30
    monkeypatch.setattr(plan_device.psutil, "virtual_memory", lambda: VM)
    monkeypatch.setattr(plan_device, "ROOT", str(tmp_path))
    os.makedirs(tmp_path / "results", exist_ok=True)
    monkeypatch.setattr(sys, "argv", ["plan_device", "--calibration", os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "calibration.json")])
    plan_device.main()
    plan = _json.load(open(tmp_path / "results" / "device_plan.json"))
    assert plan["rho_levels"] and max(plan["rho_levels"]) <= 1.05 + 1e-9
    assert plan["rho_at_zero"] <= 0.7 + 1e-9 or len(plan["models"]) == 1


def test_pulse_runs_the_full_schedule(tmp_path, monkeypatch):
    """Regression for the Study-B bug: the pulse child died at its first OFF->close and never ran the second ON segment."""
    import subprocess as sp, time as _t, csv as _csv
    from umsched import fgapp
    sched = [("off", 0.4), ("on", 1.2), ("off", 0.4), ("on", 1.2), ("off", 0.2)]
    code = ("import sys, time, os; sys.path.insert(0, %r); from umsched import fgapp; fgapp.SCHEDULE = %r; "
            "fgapp._pulse_child(0.05, time.time() + 0.1, os.getppid(), %r)") % (os.path.dirname(os.path.dirname(os.path.abspath(__file__))), sched, str(tmp_path / "pulse.csv"))
    r = sp.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=30)
    assert r.returncode == 0 and "Traceback" not in r.stderr, r.stderr[-400:]
    rows = list(_csv.DictReader(open(tmp_path / "pulse.csv")))
    assert [x["state"] for x in rows] == ["off", "on", "off", "on", "off"]


def test_paired_by_seed_uses_seeds_as_units():
    import numpy as np, pandas as pd
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "analysis"))
    from stats import paired_by_seed
    rows = [dict(seed=s, load=l, policy=p, v=(1.0 if p == "a" else 0.8) + 0.01 * s) for s in range(5) for l in (1, 2) for p in ("a", "b")]
    r = paired_by_seed(pd.DataFrame(rows), "a", "b", "v")
    assert r["n_seeds"] == 5 and r["n_neg"] == 0 and r["n_pos"] == 5 and abs(r["p"] - 0.0625) < 1e-9   # 10 rows, only 5 independent units


def test_safety_gate_refuses_every_configuration_that_panicked_the_machine(monkeypatch):
    if sys.platform != "darwin":   # no vm_stat off macOS: use the 2.27 GiB idle wired level measured on the study machine
        monkeypatch.setattr(sysmon, "vm_stat", lambda: {"wired": int(2.27 * (1 << 30))})
    """Regression for three kernel panics (results/known_failures.json). A false refusal is cheap; a false allow costs a reboot."""
    from umsched import safety
    from huggingface_hub import try_to_load_from_cache
    for t in ("reasoner", "router"):      # the 8-bit-KV transient needs the attention-head count from the model config
        if not (os.path.exists(os.path.join(STACK[t].resolve(), "config.json")) or isinstance(try_to_load_from_cache(STACK[t].repo, "config.json"), str)):
            pytest.skip("model configs not downloaded (scripts/fetch_model.sh)")
    m4 = ["router", "extractor", "summarizer", "reasoner"]
    panics = [
        (m4, "reasoner", 16384, 7.0, 16, 2048),      # panic 1
        (m4, "reasoner", 16384, 5.0, 8, 2048),       # panic 2: 8-bit KV at the default chunk
        (["router"], "router", 32768, 6.3, 16, 2048),  # panic 3: one small model, 32K context
    ]
    for mix, tgt, ctx, b, bits, step in panics:
        v = safety.check_cell(mix, tgt, ctx, 64, b, bits, step)
        assert not v.ok, f"gate allowed a configuration that panicked the machine: {mix} ctx={ctx} ballast={b} bits={bits}"
    # a no-ballast run of the same stack must still be allowed, or the gate is useless
    assert safety.check_cell(m4, "reasoner", 16384, 64, 0.0, 16, 2048).ok
