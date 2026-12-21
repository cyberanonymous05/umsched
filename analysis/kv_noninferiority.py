"""Non-inferiority of quantized KV on MMLU: paired accuracy difference with the Tango (1998) score interval; no new runs.

Each question is answered with the 16-bit cache (reference) and with the quantized cache (test). With
n01 = questions only the 16-bit cache answers correctly ("lost"), n10 = questions only the test cache answers
correctly ("gained") and N questions, the accuracy difference is (n10 - n01) / N.

Interval: Tango's asymptotic score interval for the difference of paired proportions (Tango, Stat. Med. 17:891-908,
1998; recommended by Fagerland, Lydersen and Laake, Stat. Med. 33:2850-2875, 2014). It inverts the score test
    Z(d) = (n10 - n01 - N d) / sqrt(N (2 q + d (1 - d))),
where q is the restricted maximum-likelihood estimate of P(lost) under difference d. Unlike the conditional
Clopper-Pearson mapping used in the first two versions of this script, it does not treat the observed discordance
rate as known, is not confined to [-D/N, +D/N], and has non-zero width when D = 0.

A 90% two-sided interval gives the one-sided 95% bound. Non-inferiority margin: -0.02 accuracy (two MMLU points).
Writes results/kv_noninferiority.csv (300 questions, chunks 2048 and 256) and results/kv_noninferiority_apriori.csv
(600 new questions, margin fixed in advance).
"""
from __future__ import annotations

import math
import os

import numpy as np
import pandas as pd
from scipy.optimize import brentq
from scipy.stats import norm

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MARGIN = -0.02
CONF = 0.90


def _restricted_q(n01: int, n10: int, n: int, d: float) -> float:
    """Restricted MLE of P(lost) given difference d = P(gained) - P(lost) (Tango 1998, eq. 4)."""
    a = 2.0 * n
    b = -n10 - n01 + (2.0 * n - n10 + n01) * d
    c = -n01 * d * (1.0 - d)
    return (math.sqrt(max(b * b - 4.0 * a * c, 0.0)) - b) / (2.0 * a)


def score_stat(n01: int, n10: int, n: int, d: float) -> float:
    q = _restricted_q(n01, n10, n, d)
    var = n * (2.0 * q + d * (1.0 - d))
    num = n10 - n01 - n * d
    if var <= 1e-15:
        return 0.0 if abs(num) < 1e-12 else math.copysign(1e9, num)
    return num / math.sqrt(var)


def tango_interval(n01: int, n10: int, n: int, conf: float = CONF) -> tuple[float, float, float]:
    """Returns (difference, lower, upper) for P(test correct) - P(reference correct)."""
    z = norm.ppf(0.5 + conf / 2.0)
    est = (n10 - n01) / n
    eps = 1e-10
    lo = brentq(lambda d: score_stat(n01, n10, n, d) - z, -1.0 + eps, est) if est > -1.0 + eps else -1.0
    hi = brentq(lambda d: score_stat(n01, n10, n, d) + z, est, 1.0 - eps) if est < 1.0 - eps else 1.0
    return est, lo, hi


def paired_counts(ref: np.ndarray, test: np.ndarray) -> tuple[int, int, int]:
    n01 = int(((ref == 1) & (test == 0)).sum())
    n10 = int(((ref == 0) & (test == 1)).sum())
    return n01, n10, len(ref)


def _rows(path: str, label: str) -> list[dict]:
    r = pd.read_csv(path)
    out = []
    for m, g in r.groupby("model"):
        ref = g[g.bits == 16].sort_values("q").correct.to_numpy()
        for b in sorted(x for x in g.bits.unique() if x != 16):
            test = g[g.bits == b].sort_values("q").correct.to_numpy()
            n01, n10, n = paired_counts(ref, test)
            diff, lo, hi = tango_interval(n01, n10, n)
            out.append(dict(setting=label, model=m, bits=int(b), n=n, n01=n01, n10=n10, lost=n01, gained=n10,
                            diff=diff, lo90=lo, hi90=hi, method="Tango score", noninferior=bool(lo > MARGIN)))
    return out


def _self_test() -> None:
    """Checks the closed-form restricted MLE against direct maximization, and basic interval properties."""
    from scipy.optimize import minimize_scalar
    for n01, n10, n, d in ((4, 3, 300, -0.02), (16, 15, 600, 0.01), (0, 0, 300, -0.01), (5, 9, 300, 0.0)):
        n11_plus_n00 = n - n01 - n10

        def nll(q):  # P(lost)=q, P(gained)=q+d, P(concordant)=1-2q-d
            pg, pc = q + d, 1 - 2 * q - d
            if q <= 0 or pg <= 0 or pc <= 0:
                return 1e18
            return -(n01 * math.log(q) + n10 * math.log(pg) + n11_plus_n00 * math.log(pc))
        lo_q = max(1e-12, -d + 1e-12)
        res = minimize_scalar(nll, bounds=(lo_q, (1 - d) / 2 - 1e-12), method="bounded", options={"xatol": 1e-12})
        assert abs(res.x - _restricted_q(n01, n10, n, d)) < 1e-6, (n01, n10, n, d, res.x)
    e, lo, hi = tango_interval(0, 0, 300)
    assert lo < 0 < hi, "D = 0 must give non-zero width"
    e, lo, hi = tango_interval(1, 0, 300)
    assert lo < -1 / 300, "interval must not be confined to [-D/N, D/N]"


def main() -> None:
    _self_test()
    rows = []
    for tag, label in (("", "default chunk 2048"), ("_step256", "chunk 256")):
        p = os.path.join(ROOT, "results", f"exp07_mmlu_rows{tag}.csv")
        if os.path.exists(p):
            rows += _rows(p, label)
    out = pd.DataFrame(rows)
    path = os.path.join(ROOT, "results", "kv_noninferiority.csv")
    out.to_csv(path, index=False)
    print(out.round(4).to_string(index=False))
    for (s, b), g in out.groupby(["setting", "bits"]):
        print(f"{s}, {b}-bit: non-inferior at {MARGIN:+.2f} in {int(g.noninferior.sum())}/{len(g)} models; "
              f"lowest one-sided 95% bound {g.lo90.min():+.4f}")
    p = os.path.join(ROOT, "results", "exp07_mmlu_rows_apriori.csv")
    if os.path.exists(p):
        ap = pd.DataFrame(_rows(p, "a priori, 600 new questions"))
        ap_path = os.path.join(ROOT, "results", "kv_noninferiority_apriori.csv")
        ap.to_csv(ap_path, index=False)
        print(ap.round(4).to_string(index=False))
        print(f"a priori: non-inferior in {int(ap.noninferior.sum())}/{len(ap)}; lowest bound {ap.lo90.min():+.4f}")
        print("->", ap_path)
    print("->", path)


if __name__ == "__main__":
    main()
