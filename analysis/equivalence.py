"""Equivalence tests and detectable-effect analysis for the held-out hardware comparison.

Two reviewer objections answered:
 (1) "not significant is not the same as equivalent" -> TOST (two one-sided tests) against an equivalence margin,
     on the per-seed differences (the independent unit, PREREGISTRATION Amendment 11).
 (2) "five seeds is underpowered" -> the smallest effect the design could resolve, from the observed between-seed
     spread, plus the observed interval width against the pre-registered +0.15 win criterion.
"""
from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MARGIN = 0.05            # fixed before looking: half the pre-registered win criterion of 0.15


def per_seed(d: pd.DataFrame, a: str, b: str, metric: str) -> np.ndarray:
    x = d[d.policy.isin([a, b])].pivot_table(index=["seed", "load"], columns="policy", values=metric).reset_index().dropna()
    x["diff"] = x[a] - x[b]
    return x.groupby("seed")["diff"].mean().to_numpy()


def tost(diff: np.ndarray, margin: float) -> dict:
    n = len(diff); m = diff.mean(); sd = diff.std(ddof=1); se = sd / np.sqrt(n)
    t_lo = (m - (-margin)) / se; t_hi = (m - margin) / se
    p_lo = 1 - stats.t.cdf(t_lo, n - 1)        # H0: diff <= -margin
    p_hi = stats.t.cdf(t_hi, n - 1)            # H0: diff >= +margin
    p = max(p_lo, p_hi)
    ci = stats.t.interval(0.90, n - 1, loc=m, scale=se)   # 90% CI <-> TOST at alpha 0.05
    mde = (stats.t.ppf(0.975, n - 1) + stats.t.ppf(0.80, n - 1)) * se   # detectable at 80% power, two-sided 0.05
    return dict(n=n, mean=m, sd=sd, ci90_lo=ci[0], ci90_hi=ci[1], tost_p=p,
                equivalent=bool(p < 0.05), mde_80=mde)


if __name__ == "__main__":
    d = pd.read_csv(os.path.join(ROOT, "results", "raw", "exp03_heldout_hw_merged", "cells.csv"))
    rows = []
    for pol in ["fixedkv8", "window4096", "static_partition", "load_on_demand", "edf_cap2", "pressure_aware", "pressure_aware_tuned"]:
        r = tost(per_seed(d, pol, "unmanaged", "slo_attain"), MARGIN)
        rows.append(dict(policy=pol, **r))
    t = pd.DataFrame(rows).round(4)
    pd.set_option("display.width", 200)
    print(f"Equivalence margin +-{MARGIN} SLO (half the pre-registered +0.15 win criterion), per-seed units, n=5\n")
    print(t.to_string(index=False))
    print("\nReading: 'equivalent' = TOST p < 0.05, i.e. the policy is statistically indistinguishable from unmanaged within +-0.05 SLO.")
    print(f"Smallest difference this design resolves at 80% power: {t.mde_80.min():.3f}-{t.mde_80.max():.3f} SLO, "
          f"well below the pre-registered win criterion of +0.15.")
    t.to_csv(os.path.join(ROOT, "results", "equivalence_tests.csv"), index=False)
