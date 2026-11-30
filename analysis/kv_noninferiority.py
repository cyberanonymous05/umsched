"""Non-inferiority of 8-bit KV on MMLU (paired, exact conditional interval), from existing rows; no new runs.

For paired binary outcomes the accuracy difference is (n10 - n01) / N, where n01 counts questions only the 16-bit cache answers
correctly and n10 those only the 8-bit cache answers correctly. Conditional on the D = n01 + n10 discordant questions,
n01 ~ Binomial(D, p), so an exact Clopper-Pearson interval on p maps to an interval on the difference: (D - 2 p D) / N.
A 90% two-sided interval gives one-sided 95% bounds. Non-inferiority margin: -0.02 accuracy (two MMLU points).
Writes results/kv_noninferiority.csv.
"""
from __future__ import annotations

import os

import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MARGIN = -0.02


def exact_paired(a, b, conf=0.90):
    """a, b: 0/1 arrays (reference, test). Returns diff and exact conditional interval for mean(b - a)."""
    n = len(a)
    n01 = int(((a == 1) & (b == 0)).sum())
    n10 = int(((a == 0) & (b == 1)).sum())
    d = n01 + n10
    diff = (n10 - n01) / n
    if d == 0:
        return diff, 0.0, 0.0, n01, n10
    ci = stats.binomtest(n01, d).proportion_ci(confidence_level=conf, method="exact")
    lo, hi = (d - 2 * ci.high * d) / n, (d - 2 * ci.low * d) / n
    return diff, lo, hi, n01, n10


def main() -> None:
    rows = []
    for tag, label in (("", "default chunk 2048"), ("_step256", "chunk 256")):
        p = os.path.join(ROOT, "results", f"exp07_mmlu_rows{tag}.csv")
        if not os.path.exists(p):
            continue
        r = pd.read_csv(p)
        for m, g in r.groupby("model"):
            ref = g[g.bits == 16].sort_values("q").correct.to_numpy()
            for b in sorted(x for x in g.bits.unique() if x != 16):
                test = g[g.bits == b].sort_values("q").correct.to_numpy()
                diff, lo, hi, n01, n10 = exact_paired(ref, test)
                rows.append(dict(setting=label, model=m, bits=int(b), n=len(ref), diff=diff, lo90=lo, hi90=hi, lost=n01, gained=n10,
                                 noninferior=bool(lo > MARGIN)))
    out = pd.DataFrame(rows)
    path = os.path.join(ROOT, "results", "kv_noninferiority.csv")
    out.to_csv(path, index=False)
    print(out.round(4).to_string(index=False))
    for (s, b), g in out.groupby(["setting", "bits"]):
        print(f"{s}, {b}-bit: non-inferior at {MARGIN:+.2f} in {int(g.noninferior.sum())}/{len(g)} models; lowest one-sided 95% bound {g.lo90.min():+.3f}")
    print("->", path)


if __name__ == "__main__":
    main()
