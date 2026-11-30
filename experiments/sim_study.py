"""Simulation study of the high-pressure regime that cannot be run safely on hardware.

SIMULATION, not measurement: hardware showed (a) no slowdown up to rho~1.07 and (b) a kernel panic at rho~1.28
(results/known_failures.json). Between those, the crash threshold is unknown, so we sweep fail_rho in {1.1, 1.2, 1.28}
and report every scenario. A crash loses all in-flight, queued and future requests of the run.

usage: python -m experiments.sim_study --phase tune|heldout [--trace conv|code] [--rate 0.45]
"""
from __future__ import annotations

import argparse
import itertools
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from umsched.policies import POLICIES, slo_for  # noqa: E402
from umsched.sim import SimParams, simulate  # noqa: E402
from umsched.worker import Request  # noqa: E402
from umsched.workload import make_trace_azure  # noqa: E402

KEYS = ["router", "extractor", "summarizer", "reasoner"]


def one(policy: str, trace_kind: str, rate: float, seed: int, cap: float, fail_rho: float, dur: float) -> dict:
    tr = make_trace_azure(trace_kind, rate, dur, seed)
    res, tl = simulate(tr, POLICIES[policy](), KEYS, SimParams(capacity_gib=cap, fail_rho=fail_rho, panic=True,
                                                               kvq_overhead=1.15), horizon_s=dur * 8 + 120)
    n = max(1, len(tr))
    ok = [r for r in res if not r["error"] and r["t_first"]]
    met = [r for r in ok if r["t_first"] - r["t_arrival"] <= slo_for(Request(rid=0, model=r["model"], n_prompt=r["n_prompt"], n_gen=0))]
    ttft = np.array([r["t_first"] - r["t_arrival"] for r in ok]) if ok else np.array([np.nan])
    return dict(policy=policy, trace=trace_kind, rate=rate, seed=seed, cap_gib=cap, fail_rho=fail_rho, offered=len(tr),
                slo_attain=len(met) / n, crashed=int(any(r["error"] == "panic" for r in res)),
                shed=sum(r["error"] == "shed" for r in res), lost=sum(r["error"] == "panic" for r in res) / n,
                ttft_p95_ms=1e3 * float(np.nanpercentile(ttft, 95)),
                frac_quant=float(np.mean([bool(r["kv_bits"]) for r in ok])) if ok else 0.0,
                frac_trunc=float(np.mean([bool(r["max_kv_size"]) for r in ok])) if ok else 0.0,
                peak_used_gib=max(x[1] for x in tl) if tl else 0.0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", default="tune", choices=["tune", "heldout"])
    ap.add_argument("--policies", default="unmanaged,fixedkv8,edf_cap2,window4096,static_partition,load_on_demand,"
                                          "pressure_aware,pa_overdue,pa_overdue_m50,pa_overdue_m25,pa_overdue_m50_k4")
    ap.add_argument("--trace", default="conv")
    ap.add_argument("--rate", type=float, default=0.45)
    ap.add_argument("--caps", default="5.5,6.0,6.5,7.0,8.0")
    ap.add_argument("--fail", default="1.1,1.2,1.28")
    ap.add_argument("--dur", type=float, default=120.0)
    ap.add_argument("--seeds", default=None, help="override seed list, e.g. 11,12,13")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    seeds = [int(x) for x in a.seeds.split(",")] if a.seeds else ([1, 2, 3] if a.phase == "tune" else list(range(11, 19)))
    rows = []
    grid = list(itertools.product(a.policies.split(","), [float(c) for c in a.caps.split(",")],
                                  [float(f) for f in a.fail.split(",")], seeds))
    for k, (pol, cap, fr, seed) in enumerate(grid):
        rows.append(one(pol, a.trace, a.rate, seed, cap, fr, a.dur))
        if k % 50 == 0:
            print(f"{k}/{len(grid)}", flush=True)
    df = pd.DataFrame(rows)
    out = a.out or os.path.join(ROOT, "results", f"sim_{a.phase}_{a.trace}_r{a.rate:g}.csv")
    df.to_csv(out, index=False)
    print("->", out)
    pd.set_option("display.width", 220)
    g = df.groupby(["fail_rho", "cap_gib", "policy"]).agg(slo=("slo_attain", "mean"), crash=("crashed", "mean"),
                                                         p95=("ttft_p95_ms", "mean")).round(3)
    print(g.unstack("policy")["slo"].to_string())


if __name__ == "__main__":
    main()
