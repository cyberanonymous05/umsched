"""Grid-search the proposed controller's parameters on TUNING seeds (1-3) in the simulator.

Objective (fixed before running): mean SLO attainment over {capacities} x {fail_rho scenarios} x seeds, with crashes counting
as lost requests. Ties within 0.005 -> higher worst-case SLO, then fewer parameters changed from default.
Writes results/selected_variant.json with explicit parameters (read by `pressure_aware_tuned`).
"""
from __future__ import annotations

import itertools
import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from umsched import policies  # noqa: E402
from experiments.sim_study import KEYS  # noqa: E402,F401
from umsched.policies import make_pa, slo_for  # noqa: E402
from umsched.sim import SimParams, simulate  # noqa: E402
from umsched.worker import Request  # noqa: E402
from umsched.workload import make_trace_azure  # noqa: E402
import numpy as np  # noqa: E402

# margins below -0.4 GiB are excluded: demand/capacity above ~1.07 has no survival evidence (results/known_failures.json)
GRID = dict(margin_gib=[-0.4, -0.2, 0.0, 0.1, 0.25, 0.5, 0.75], k_max=[2, 3, 4], overdue=[True], proactive=[None, 0.8])
CAPS, FAILS, SEEDS, RATE, DUR = [5.5, 6.0, 6.5, 7.0, 8.0], [1.1, 1.2, 1.28], [1, 2, 3], 0.45, 120.0


def score(params: dict) -> tuple[float, float]:
    vals = []
    for cap, fr, seed in itertools.product(CAPS, FAILS, SEEDS):
        tr = make_trace_azure("conv", RATE, DUR, seed)
        res, _ = simulate(tr, make_pa(**params), KEYS, SimParams(capacity_gib=cap, fail_rho=fr, panic=True, kvq_overhead=1.15),
                          horizon_s=DUR * 8 + 120)
        met = sum(1 for r in res if not r["error"] and r["t_first"] and
                  r["t_first"] - r["t_arrival"] <= slo_for(Request(rid=0, model=r["model"], n_prompt=r["n_prompt"], n_gen=0)))
        vals.append(met / max(1, len(tr)))
    return float(np.mean(vals)), float(np.min(vals))


if __name__ == "__main__":
    rows = []
    for combo in itertools.product(*GRID.values()):
        p = dict(zip(GRID.keys(), combo))
        m, w = score(p)
        rows.append({**p, "mean_slo": m, "worst_slo": w})
        print(p, round(m, 4), round(w, 4), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(ROOT, "results", "sim_tune_pa_grid.csv"), index=False)
    top = df.mean_slo.max()
    near = df[df.mean_slo >= top - 0.005].sort_values(["worst_slo", "margin_gib"], ascending=[False, True])
    best = near.iloc[0]
    params = dict(margin_gib=float(best.margin_gib), k_max=int(best.k_max), overdue=bool(best.overdue),
                  proactive=None if pd.isna(best.proactive) else float(best.proactive))
    json.dump({"selected": "param_grid", "params": params, "mean_slo": float(best.mean_slo), "worst_slo": float(best.worst_slo),
               "tuning_seeds": SEEDS, "regime": "simulation (crash modelled)"}, open(os.path.join(ROOT, "results", "selected_variant.json"), "w"), indent=1)
    print("SELECTED", params, "mean", round(best.mean_slo, 4), "worst", round(best.worst_slo, 4))
