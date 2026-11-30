"""Simulator validation across every available unmanaged hardware cell (not just one).

For each cell: rebuild the offered request list from the measured results, replay it in the simulator with a large
memory capacity (so only the contention/latency model is exercised), and compare per-request TTFT and end-to-end latency.
Reports the distribution of errors over cells, and the error as a function of concurrency. CPU only.
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from umsched.policies import POLICIES  # noqa: E402
from umsched.sim import SimParams, simulate  # noqa: E402
from umsched.worker import Request  # noqa: E402

PATTERNS = ["exp03_heldout_hw/*unmanaged*", "exp03_gate1b/*unmanaged*", "exp03_explore_b4/*unmanaged*",
            "exp03_studyB_heldout/*unmanaged*", "exp03_smoke2_*/*unmanaged*"]


def one(cell: str, alpha: float) -> dict | None:
    meta = json.load(open(os.path.join(cell, "meta.json")))
    res = [r for r in json.load(open(os.path.join(cell, "results.json"))) if not r["error"] and r["t_first"]]
    if len(res) < 10:
        return None
    t0 = min(r["t_arrival"] for r in res)
    trace = [Request(rid=r["rid"], model=r["model"], n_prompt=r["n_prompt"], n_gen=max(4, r["n_gen_done"]),
                     t_arrival=r["t_arrival"] - t0) for r in res]
    sim, _ = simulate(trace, POLICIES["unmanaged"](), meta["models"], SimParams(capacity_gib=64.0, alpha=alpha),
                      horizon_s=max(r.t_arrival for r in trace) * 8 + 300)
    hw_t = {r["rid"]: r["t_first"] - r["t_arrival"] for r in res}
    hw_e = {r["rid"]: r["t_end"] - r["t_arrival"] for r in res}
    s_t = {r["rid"]: r["t_first"] - r["t_arrival"] for r in sim if not r["error"] and r["t_first"]}
    s_e = {r["rid"]: r["t_end"] - r["t_arrival"] for r in sim if not r["error"] and r["t_first"]}
    ids = sorted(set(hw_t) & set(s_t))
    if len(ids) < 10:
        return None
    h, s = np.array([hw_t[i] for i in ids]), np.array([s_t[i] for i in ids])
    he, se = np.array([hw_e[i] for i in ids]), np.array([s_e[i] for i in ids])
    return dict(cell=os.path.basename(cell), run=os.path.basename(os.path.dirname(cell)), n=len(ids), alpha=alpha,
                spearman_ttft=float(stats.spearmanr(h, s)[0]), mdape_ttft=float(np.median(np.abs(s - h) / np.maximum(h, 1e-3))),
                mdape_e2e=float(np.median(np.abs(se - he) / np.maximum(he, 1e-3))),
                p95_hw=float(np.percentile(h, 95)), p95_sim=float(np.percentile(s, 95)),
                p95_ratio=float(np.percentile(s, 95) / max(1e-6, np.percentile(h, 95))))


def main() -> None:
    cells = sorted(sum((glob.glob(os.path.join(ROOT, "results", "raw", p)) for p in PATTERNS), []))
    cells = [c for c in cells if os.path.exists(os.path.join(c, "meta.json"))]
    print(f"{len(cells)} unmanaged cells found")
    best_alpha, best = None, None
    for alpha in (0.75, 1.0):
        rows = [r for c in cells if (r := one(c, alpha))]
        t = pd.DataFrame(rows)
        med = t.mdape_e2e.median()
        print(f"alpha={alpha}: cells={len(t)} median MdAPE e2e={med:.3f} ttft={t.mdape_ttft.median():.3f} "
              f"median Spearman={t.spearman_ttft.median():.3f}")
        if best is None or med < best:
            best, best_alpha, bt = med, alpha, t
    pd.set_option("display.width", 220)
    print(f"\nper-cell detail at alpha={best_alpha}:")
    print(bt.round(3).to_string(index=False))
    print(f"\nSUMMARY (alpha={best_alpha}, {len(bt)} cells, {int(bt.n.sum())} requests): "
          f"Spearman TTFT median {bt.spearman_ttft.median():.3f} [min {bt.spearman_ttft.min():.3f}], "
          f"MdAPE TTFT {bt.mdape_ttft.median():.3f}, e2e {bt.mdape_e2e.median():.3f}, "
          f"p95 ratio median {bt.p95_ratio.median():.3f} (range {bt.p95_ratio.min():.2f}-{bt.p95_ratio.max():.2f})")
    bt.to_csv(os.path.join(ROOT, "results", "sim_validation_all.csv"), index=False)


if __name__ == "__main__":
    main()
