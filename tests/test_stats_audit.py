"""Independent checks of the inferential code (2026-10-29 audit): every function is compared with a from-scratch computation."""
import itertools
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "analysis"))
from equivalence import tost  # noqa: E402
from kv_noninferiority import paired_counts, tango_interval  # noqa: E402
from stats import paired_by_seed  # noqa: E402


def exact_signed_rank_p(d: np.ndarray) -> float:
    """Exact two-sided Wilcoxon signed-rank p by enumerating all 2^n sign patterns (no ties, no zeros)."""
    r = stats.rankdata(np.abs(d)); w_obs = r[d > 0].sum(); mu = r.sum() / 2
    tot = [abs(sum(r[i] for i, s in enumerate(signs) if s) - mu) for signs in itertools.product([0, 1], repeat=len(d))]
    return float(np.mean(np.array(tot) >= abs(w_obs - mu) - 1e-12))


def test_exact_wilcoxon_minimum_p_with_five_seeds():
    d = np.array([-0.2, -0.1, -0.15, -0.3, -0.05])
    assert abs(stats.wilcoxon(d).pvalue - 0.0625) < 1e-12 and abs(exact_signed_rank_p(d) - 0.0625) < 1e-12


def test_scipy_wilcoxon_matches_enumeration_without_ties():
    rng = np.random.default_rng(1)
    for _ in range(20):
        d = rng.normal(size=8)
        assert abs(stats.wilcoxon(d).pvalue - exact_signed_rank_p(d)) < 1e-9


def test_paired_by_seed_averages_loads_within_a_seed_and_flags_exactness():
    rows = []
    for seed, (a, b) in enumerate([(0.30, 0.40), (0.50, 0.65), (0.20, 0.38), (0.45, 0.50), (0.35, 0.60)], start=1):
        for load, off in ((0.6, 0.0), (0.9, 0.02)):
            rows += [dict(seed=seed, load=load, policy="x", m=a + off), dict(seed=seed, load=load, policy="u", m=b + off)]
    r = paired_by_seed(pd.DataFrame(rows), "x", "u", "m")
    assert r["n_seeds"] == 5 and r["n_neg"] == 5 and abs(r["p"] - 0.0625) < 1e-12 and r["p_exact"]
    assert abs(r["mean_diff"] - np.mean([-0.10, -0.15, -0.18, -0.05, -0.25])) < 1e-12
    tied = pd.DataFrame([dict(seed=s, load=1.0, policy=p, m=v) for s, (x, u) in enumerate([(1, 1), (2, 3), (3, 4), (5, 8), (6, 9)]) for p, v in (("x", x), ("u", u))])
    assert not paired_by_seed(tied, "x", "u", "m")["p_exact"]            # a zero difference -> scipy approximates; the flag says so


def test_tost_equals_two_one_sided_t_tests():
    d = np.array([0.012, -0.020, 0.031, 0.004, -0.008])
    r = tost(d, 0.05)
    p_lo = stats.ttest_1samp(d + 0.05, 0, alternative="greater").pvalue
    p_hi = stats.ttest_1samp(d - 0.05, 0, alternative="less").pvalue
    assert abs(r["tost_p"] - max(p_lo, p_hi)) < 1e-12
    ci = stats.t.interval(0.90, 4, loc=d.mean(), scale=stats.sem(d))
    assert abs(r["ci90_lo"] - ci[0]) < 1e-12 and abs(r["ci90_hi"] - ci[1]) < 1e-12
    assert (r["tost_p"] < 0.05) == (ci[0] > -0.05 and ci[1] < 0.05)   # TOST at 0.05 <=> the 90% interval lies inside the margin


def test_tango_interval_matches_score_inversion_from_scratch():
    """Third version: the Tango score interval (replacing the conditional Clopper-Pearson mapping) is checked against a
    from-scratch inversion: restricted MLE by numerical maximization, score statistic, bounds by a grid search."""
    from scipy.optimize import minimize_scalar
    a = np.r_[np.ones(250), np.ones(6), np.zeros(4), np.zeros(40)]
    b = np.r_[np.ones(250), np.zeros(6), np.ones(4), np.zeros(40)]
    n01, n10, n = paired_counts(a, b)
    assert (n01, n10, n) == (6, 4, 300)
    est, lo, hi = tango_interval(n01, n10, n, 0.90)
    assert abs(est - (4 - 6) / 300) < 1e-12
    z = stats.norm.ppf(0.95)

    def score(d):
        rest = n - n01 - n10

        def nll(q):
            pg, pc = q + d, 1 - 2 * q - d
            if q <= 0 or pg <= 0 or pc <= 0:
                return 1e18
            return -(n01 * np.log(q) + n10 * np.log(pg) + rest * np.log(pc))
        q = minimize_scalar(nll, bounds=(max(1e-12, -d + 1e-12), (1 - d) / 2 - 1e-12), method="bounded",
                            options={"xatol": 1e-12}).x
        return (n10 - n01 - n * d) / np.sqrt(n * (2 * q + d * (1 - d)))
    grid = np.arange(-0.06, 0.04, 5e-5)
    inside = [d for d in grid if abs(score(d)) <= z]
    assert abs(min(inside) - lo) < 1e-4 and abs(max(inside) - hi) < 1e-4
    assert tango_interval(1, 0, 300)[1] < -1 / 300   # not confined to [-D/N, D/N], unlike the conditional mapping
    assert tango_interval(0, 0, 300)[1] < 0 < tango_interval(0, 0, 300)[2]   # D = 0 gives non-zero width
    # values reported in the manuscript (one-sided 95% lower bounds)
    assert round(tango_interval(4, 3, 300)[1], 4) == -0.0207
    assert round(tango_interval(16, 15, 600)[1], 4) == -0.0176
