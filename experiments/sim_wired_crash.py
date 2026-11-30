"""Crash-regime SIMULATION with the crash modelled on WIRED memory (PREREGISTRATION Amendment 19).

SIMULATION, not measurement: the crash threshold T is assumed (swept over 14.50, 14.81, 14.88 GiB; the observed panics were at 14.88-14.89,
the highest completed cell reached 14.81). Replaces the demand/capacity crash of experiments/sim_study.py, which Sec. IV of the paper shows
is the wrong variable. Nothing is tuned: policies, seeds and scenarios were fixed in the amendment before this script was written.

usage: python -m experiments.sim_wired_crash [--check] [--ballast 4.25,5.25,5.75,6.25,6.75]
"""
from __future__ import annotations

import argparse
import itertools
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from umsched import wired_model  # noqa: E402
from umsched.models import STACK  # noqa: E402
from umsched.policies import ACT_GIB, POLICIES, WEIGHTS_GIB, WiredGate, slo_for  # noqa: E402
from umsched.sim import SimParams, simulate  # noqa: E402
from umsched.worker import Request  # noqa: E402
from umsched.workload import make_trace_azure  # noqa: E402

KEYS = ["router", "extractor", "summarizer", "reasoner"]
GIB = float(1 << 30)
CAP_OFFSET = 12.24      # rho-view capacity C = 12.24 - B (both analytic rho values of overcommit_fit.json give 12.23-12.25)
POLICY_LIST = ["unmanaged", "edf_cap2", "pressure_aware_tuned", "wired_gate"]


def model_check() -> dict:
    """W0: does the wired model reproduce the wired level of the two panics it can represent?"""
    def one_request(model, ctx, gen, ballast):
        kv = (ctx + gen) * STACK[model].kv_bytes_per_token(16)
        return ballast + wired_model.BASE_WIRED_GIB + wired_model.executing_wired_gib(model, WEIGHTS_GIB[model], ACT_GIB[model], kv)
    p1, p3 = one_request("reasoner", 16384, 64, 7.0), one_request("router", 32768, 64, 6.3)
    return dict(panic1=dict(predicted=round(p1, 3), observed=14.89, error=round(p1 - 14.89, 3)),
                panic3=dict(predicted=round(p3, 3), observed=14.88, error=round(p3 - 14.88, 3)),
                W0_pass=bool(abs(p1 - 14.89) <= 1.0 and abs(p3 - 14.88) <= 1.0),
                k={m: round(v, 3) for m, v in wired_model.K.items()})


def one(policy: str, ballast: float, T: float, seed: int, rate: float, dur: float, scale: float = 1.0, delta: float = 0.0) -> dict:
    tr = make_trace_azure("conv", rate, dur, seed)
    params = SimParams(capacity_gib=CAP_OFFSET - ballast, wired_crash_gib=T, ballast_gib=ballast, panic=True, kvq_overhead=1.15, exec_scale=scale)
    pol = WiredGate(scale=scale, delta=delta) if policy == "wired_gate" else POLICIES[policy]()
    res, tl = simulate(tr, pol, KEYS, params, horizon_s=dur * 8 + 120)
    n = max(1, len(tr))
    ok = [r for r in res if not r["error"] and r["t_first"]]
    met = [r for r in ok if r["t_first"] - r["t_arrival"] <= slo_for(Request(rid=0, model=r["model"], n_prompt=r["n_prompt"], n_gen=0))]
    return dict(policy=policy, scale=scale, delta=delta if policy == "wired_gate" else 0.0, ballast=ballast, T=T, seed=seed, offered=len(tr), slo_attain=len(met) / n,
                crashed=int(any(r["error"] == "panic" for r in res)), shed=sum(r["error"] == "shed" for r in res),
                peak_wired_gib=round(float(tl.peak_wired_gib), 3))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--check", action="store_true", help="only run the W0 model check")
    ap.add_argument("--ballast", default="4.25,5.25,5.75,6.25,6.75")
    ap.add_argument("--thresholds", default="14.5,14.81,14.88")
    ap.add_argument("--seeds", default="11,12,13,14,15,16,17,18")
    ap.add_argument("--policies", default=",".join(POLICY_LIST))
    ap.add_argument("--rate", type=float, default=0.45)
    ap.add_argument("--dur", type=float, default=120.0)
    ap.add_argument("--scale", type=float, default=1.0, help="executing-wired scale (1.0 = first run; 0.71 = Amendment 19b calibration, NOT validated on V2)")
    ap.add_argument("--deltas", default="0", help="gate under-prediction levels (wired_gate only)")
    ap.add_argument("--out", default=os.path.join(ROOT, "results", "sim_wired_crash_conv_r0.45.csv"))
    a = ap.parse_args()
    chk = model_check()
    print("W0 model check:", json.dumps(chk))
    if a.check:
        return
    grid = [(pol, b, T, seed, dl) for pol, b, T, seed in itertools.product(a.policies.split(","), [float(b) for b in a.ballast.split(",")],
                                                                           [float(t) for t in a.thresholds.split(",")], [int(s) for s in a.seeds.split(",")])
            for dl in ([float(x) for x in a.deltas.split(",")] if pol == "wired_gate" else [0.0])]
    rows = []
    for k, (pol, b, T, seed, dl) in enumerate(grid):
        rows.append(one(pol, b, T, seed, a.rate, a.dur, a.scale, dl))
        if k % 60 == 0:
            print(f"{k}/{len(grid)}", flush=True)
    d = pd.DataFrame(rows)
    d.to_csv(a.out, index=False)
    print("->", a.out)
    pd.set_option("display.width", 200)
    print("\ncrash share by policy x threshold (pooled over ballast and seeds):")
    d["pol_delta"] = d.policy + np.where(d.policy == "wired_gate", " d=" + d.delta.astype(str), "")
    print(d.pivot_table(index="pol_delta", columns="T", values="crashed", aggfunc="mean").round(3).to_string())
    print("\ncrash share by policy x ballast (pooled over thresholds and seeds):")
    print(d.pivot_table(index="pol_delta", columns="ballast", values="crashed", aggfunc="mean").round(3).to_string())
    print("\nmean SLO by policy x ballast (crash = lost requests):")
    print(d.pivot_table(index="pol_delta", columns="ballast", values="slo_attain", aggfunc="mean").round(3).to_string())


if __name__ == "__main__":
    main()
