"""Quantify the one methodological weakness found in the 2026-10-29 audit of the inferential code: percentile-bootstrap intervals over a handful of
seeds undercover. Writes results/stats_audit.json: (1) simulated coverage of the percentile bootstrap vs the t interval at n = 5 and 8 seeds;
(2) t-based 95% intervals for the held-out hardware comparison (Table VI) from the per-seed mean and SD already in results/equivalence_tests.csv."""
import json, os
import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rng = np.random.default_rng(2026)


def coverage(n: int, reps: int = 6000, B: int = 1000) -> dict:
    hit_b = hit_t = 0
    for _ in range(reps):
        x = rng.normal(0.0, 1.0, n)
        bs = x[rng.integers(0, n, (B, n))].mean(1)
        lo, hi = np.percentile(bs, [2.5, 97.5])
        hit_b += lo <= 0 <= hi
        h = stats.t.ppf(0.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
        hit_t += x.mean() - h <= 0 <= x.mean() + h
    return dict(n=n, percentile_bootstrap=hit_b / reps, t_interval=hit_t / reps)


out = {"coverage_of_nominal_95pct": [coverage(5), coverage(8)]}
eq = pd.read_csv(os.path.join(ROOT, "results", "equivalence_tests.csv"))
rows = []
for r in eq.itertuples():
    h = stats.t.ppf(0.975, r.n - 1) * r.sd / np.sqrt(r.n)
    rows.append(dict(policy=r.policy, mean=r.mean, t95_lo=r.mean - h, t95_hi=r.mean + h, excludes_zero=bool(r.mean - h > 0 or r.mean + h < 0)))
out["table_vi_t_intervals"] = rows
json.dump(out, open(os.path.join(ROOT, "results", "stats_audit.json"), "w"), indent=1)
print(json.dumps(out["coverage_of_nominal_95pct"]))
print(pd.DataFrame(rows).round(3).to_string(index=False))
