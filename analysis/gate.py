"""Evaluate Gate 1 (PREREGISTRATION.md) on an exp01 run directory. Prints facts, not spin."""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from summarize import load_cells  # noqa: E402

run = sys.argv[1]
df = load_cells(run)
df.to_csv(os.path.join(run, "summary.csv"), index=False)
bad = df[df.error.fillna("").astype(str).str.len() > 0]
ok = df[df.error.fillna("").astype(str).str.len() == 0].copy()
print(f"cells={df.cell.nunique()} requests_ok={len(ok)} errors={len(bad)} aborted_cells={df[df.aborted == True].cell.nunique()}")
hits = []
for ctx, g in ok.groupby("ctx"):
    best_dec, best_p95 = g.dec_ms_mean.min(), g.dec_ms_p95.min()
    for _, r in g.iterrows():
        if r.dec_ms_mean >= 3 * best_dec or r.dec_ms_p95 >= 5 * best_p95:
            hits.append((ctx, r.ballast_gib, round(r.dec_ms_mean / best_dec, 1), round(r.dec_ms_p95 / best_p95, 1)))
print("slowdown cliff cells (ctx, ballast, mean_ratio, p95_ratio):", sorted(set(hits)) or "none")
if len(bad):
    print("failure cells:")
    print(bad[["cell", "error"]].drop_duplicates().to_string(index=False))
slow, fail = bool(hits), bool(len(bad))
n_levels = df.ballast_gib.nunique()
if not (slow or fail) and n_levels < 2:
    print(f"GATE 1: INCONCLUSIVE -- only {n_levels} ballast level(s); the criterion compares across levels. Not evidence of 'no cliff'.")
else:
    print("GATE 1:", "PASS" if (slow or fail) else "FAIL", f"(slowdown={slow}, hard_failure={fail}, levels={n_levels})")
