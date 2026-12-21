"""Paired significance + effect sizes for policy comparisons (PREREGISTRATION.md Gate 2).

Pairing unit = (ballast, load, seed): every policy sees the identical trace for that unit.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats


def t_ci(x, conf: float = 0.95) -> tuple[float, float]:
    """t interval for the mean of independent units (seeds, windows, repetitions). The paper's single interval method for
    means: a simulation (analysis/stats_audit.py) showed that a percentile bootstrap over five to eight seeds undercovers
    (about 83% and 88% for a nominal 95%), whereas t intervals cover correctly."""
    x = np.asarray([v for v in np.asarray(x, dtype=float) if np.isfinite(v)])
    if len(x) < 2:
        return (float("nan"), float("nan"))
    h = stats.t.ppf(0.5 + conf / 2, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return (float(x.mean() - h), float(x.mean() + h))


def cluster_t(X, y, cluster, conf: float = 0.95):
    """OLS with cluster-robust (CR1) standard errors and a t interval with G-1 degrees of freedom (G = number of clusters).
    The independent unit is the cluster (a cell); this is the t interval over clusters used for the pooled regressions.
    Returns (beta, lo, hi) as arrays over the columns of X."""
    X = np.asarray(X, float); y = np.asarray(y, float); cl = np.asarray(cluster)
    n, k = X.shape
    XtX_inv = np.linalg.pinv(X.T @ X)
    beta = XtX_inv @ X.T @ y
    u = y - X @ beta
    groups = np.unique(cl); G = len(groups)
    meat = np.zeros((k, k))
    for g in groups:
        m = cl == g
        s_g = X[m].T @ u[m]
        meat += np.outer(s_g, s_g)
    c = (G / (G - 1)) * ((n - 1) / (n - k))
    V = c * XtX_inv @ meat @ XtX_inv
    se = np.sqrt(np.clip(np.diag(V), 0, None))
    q = stats.t.ppf(0.5 + conf / 2, G - 1)
    return beta, beta - q * se, beta + q * se


def paired_compare(cells: pd.DataFrame, a: str, b: str, metric: str, by=("ballast", "load")) -> pd.DataFrame:
    """For each operating point, paired difference (a - b) of `metric` across seeds."""
    rows = []
    for key, g in cells.groupby(list(by)):
        pa = g[g.policy == a].set_index("seed")[metric]
        pb = g[g.policy == b].set_index("seed")[metric]
        idx = pa.index.intersection(pb.index)
        d = (pa.loc[idx] - pb.loc[idx]).to_numpy(dtype=float)
        d = d[np.isfinite(d)]
        row = dict(zip(by, key if isinstance(key, tuple) else (key,)))
        row.update(n=len(d), mean_diff=float(d.mean()) if len(d) else np.nan)
        if len(d) >= 5 and np.any(d != 0):
            row["wilcoxon_p"] = float(stats.wilcoxon(d, alternative="two-sided").pvalue)
        else:
            row["wilcoxon_p"] = np.nan                    # not enough seeds / all ties: do not claim significance
        if len(d) >= 2:
            rng = np.random.default_rng(0)
            bs = rng.choice(d, size=(4000, len(d))).mean(axis=1)
            row["ci_lo"], row["ci_hi"] = (float(x) for x in np.percentile(bs, [2.5, 97.5]))
            row["cohen_dz"] = float(d.mean() / d.std(ddof=1)) if d.std(ddof=1) > 0 else np.inf
        rows.append(row)
    return pd.DataFrame(rows)


def gate2(cells: pd.DataFrame, ours="pressure_aware_tuned", baselines=None) -> dict:
    """Pre-registered controller-win criterion (Amendment 6), with the Amendment 11 correction: a level is a test point only
    if the best baseline's mean SLO there is < 0.90; win = ours >= best baseline + 0.15 AND exact Wilcoxon p < 0.05.
    Amendment 6 paired on (seed, load); Amendment 11 found that the two loads of a seed share a trace segment, so the
    operative test is over SEEDS (`p_seed`, via paired_by_seed). The (seed, load) p is kept only as `p_pooled_superseded`."""
    baselines = baselines or [p for p in cells.policy.unique() if p != ours and not p.startswith("pa_") and p != "pressure_aware"]
    wins = []
    for bal, g in cells.groupby("ballast"):
        means = {p: g[g.policy == p].slo_attain.mean() for p in baselines if (g.policy == p).any()}
        if not means:
            continue
        best_name = max(means, key=means.get)
        best = means[best_name]
        if best >= 0.90:
            continue
        mine = g[g.policy == ours].slo_attain.mean()
        c = paired_pooled(g, ours, best_name, "slo_attain")
        p_pooled = float(c.wilcoxon_p.iloc[0]) if len(c) else np.nan
        sd = paired_by_seed(g, ours, best_name, "slo_attain") if (g.policy == ours).any() else dict(n_seeds=0, p=np.nan)
        p = sd["p"]
        ok = (mine - best >= 0.15) and np.isfinite(p) and p < 0.05
        wins.append(dict(ballast=bal, best_baseline=best_name, base_slo=best, our_slo=mine, diff=mine - best,
                         n_seeds=sd["n_seeds"], p_seed=p, p_pooled_superseded=p_pooled, win=ok))
    out = pd.DataFrame(wins)
    verdict = ("NO TEST POINTS (best baseline >= 0.90 SLO at every level)" if out.empty else "PASS" if out.win.any() else "FAIL")
    return dict(table=out, verdict=verdict)


def paired_pooled(cells: pd.DataFrame, a: str, b: str, metric: str, by: str = "ballast") -> pd.DataFrame:
    """Pair on (seed, load) inside each `by` group, so 5 seeds x 2 loads = 10 pairs. Exact two-sided Wilcoxon needs
    n >= 6 pairs to reach p < 0.05 (min p = 2/2^n); with 5 pairs the smallest attainable p is 0.0625."""
    rows = []
    for key, g in cells.groupby(by):
        pa = g[g.policy == a].set_index(["seed", "load"])[metric]
        pb = g[g.policy == b].set_index(["seed", "load"])[metric]
        idx = pa.index.intersection(pb.index)
        d = (pa.loc[idx] - pb.loc[idx]).to_numpy(dtype=float)
        d = d[np.isfinite(d)]
        r = dict(**{by: key}, n_pairs=len(d), mean_diff=float(d.mean()) if len(d) else np.nan,
                 wilcoxon_p=float(stats.wilcoxon(d).pvalue) if len(d) >= 6 and np.any(d != 0) else np.nan)
        if len(d) >= 2:
            rng = np.random.default_rng(0)
            bs = rng.choice(d, size=(4000, len(d))).mean(axis=1)
            r["ci_lo"], r["ci_hi"] = (float(x) for x in np.percentile(bs, [2.5, 97.5]))
        rows.append(r)
    return pd.DataFrame(rows)


def paired_by_seed(cells: pd.DataFrame, a: str, b: str, metric: str) -> dict:
    """Independent-unit analysis (PREREGISTRATION Amendment 11): average the (seed, load) differences within a seed, then
    report a t interval over seeds (the paper's interval; the percentile bootstrap is kept as boot_lo/boot_hi for the
    archive) and run an exact Wilcoxon over seeds. Smallest attainable p: 0.0625 (5 seeds), 0.0078 (8 seeds)."""
    x = cells[cells.policy.isin([a, b])].pivot_table(index=["seed", "load"], columns="policy", values=metric).reset_index().dropna()
    x["diff"] = x[a] - x[b]
    s = x.groupby("seed")["diff"].mean()
    rng = np.random.default_rng(0)
    bs = rng.choice(s.to_numpy(), size=(4000, len(s))).mean(axis=1)      # kept for the archive only (undercovers)
    v = s.to_numpy()
    tlo, thi = t_ci(v)
    exact = bool(np.all(v != 0) and len(np.unique(np.abs(v))) == len(v))      # scipy uses a normal approximation when there are zeros or tied |d|
    return dict(n_seeds=int(len(s)), mean_diff=float(s.mean()), ci_lo=tlo, ci_hi=thi, ci_method="t over seeds",
                boot_lo=float(np.percentile(bs, 2.5)), boot_hi=float(np.percentile(bs, 97.5)),
                n_neg=int((s < 0).sum()), n_pos=int((s > 0).sum()), p=float(stats.wilcoxon(s).pvalue) if np.any(s != 0) else float("nan"), p_exact=exact)
