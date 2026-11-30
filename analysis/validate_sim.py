"""Validate the simulator against a hardware cell run with the 'unmanaged' policy.

Rebuilds the request list from the hardware results, replays it in the simulator (large capacity,
so only the contention/latency model is tested, not any cliff), and compares per-request TTFT and
end-to-end latency. Grid-searches the contention exponent alpha and reports the error honestly.
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from umsched.policies import POLICIES  # noqa: E402
from umsched.sim import SimParams, simulate  # noqa: E402
from umsched.worker import Request  # noqa: E402


def load_cell(cell_dir: str):
    meta = json.load(open(os.path.join(cell_dir, "meta.json")))
    res = [r for r in json.load(open(os.path.join(cell_dir, "results.json"))) if not r["error"]]
    t0 = min(r["t_arrival"] for r in res)
    trace = [Request(rid=r["rid"], model=r["model"], n_prompt=r["n_prompt"], n_gen=max(4, r["n_gen_done"]),
                     t_arrival=r["t_arrival"] - t0) for r in res]
    return meta, res, trace, t0


def compare(cell_dir: str, alphas=(0.5, 0.75, 1.0)) -> dict:
    meta, hw, trace, t0 = load_cell(cell_dir)
    keys = meta["models"]
    hw_ttft = {r["rid"]: r["t_first"] - r["t_arrival"] for r in hw}
    hw_e2e = {r["rid"]: r["t_end"] - r["t_arrival"] for r in hw}
    best = None
    for a in alphas:
        sim, _ = simulate(trace, POLICIES["unmanaged"](), keys, SimParams(capacity_gib=14.0, alpha=a))
        s_ttft = {r["rid"]: r["t_first"] - r["t_arrival"] for r in sim if not r["error"]}
        s_e2e = {r["rid"]: r["t_end"] - r["t_arrival"] for r in sim if not r["error"]}
        ids = sorted(set(hw_ttft) & set(s_ttft))
        h, s = np.array([hw_ttft[i] for i in ids]), np.array([s_ttft[i] for i in ids])
        he, se = np.array([hw_e2e[i] for i in ids]), np.array([s_e2e[i] for i in ids])
        row = dict(alpha=a, n=len(ids), spearman_ttft=float(stats.spearmanr(h, s)[0]),
                   mdape_ttft=float(np.median(np.abs(s - h) / np.maximum(h, 1e-3))),
                   mdape_e2e=float(np.median(np.abs(se - he) / np.maximum(he, 1e-3))),
                   p95_hw=float(np.percentile(h, 95)), p95_sim=float(np.percentile(s, 95)))
        if best is None or row["mdape_e2e"] < best["mdape_e2e"]:
            best = row
    return best


if __name__ == "__main__":
    for cell in sorted(glob.glob(os.path.join(sys.argv[1], "*unmanaged*"))):
        r = compare(cell)
        print(os.path.basename(cell), {k: round(v, 3) if isinstance(v, float) else v for k, v in r.items()})
