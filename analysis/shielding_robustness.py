"""POST-HOC robustness of the shielding result (PREREGISTRATION Amendment 18; predictions fixed before this script was run).

Reads only results/pooled_shielding.csv (the per-request table of Amendment 13); no hardware, no raw logs.
Checks S1-S6 are defined in the amendment. Solo decodes = other requests in flight < 0.1, as in analysis/pooled_shielding.py.
Writes results/shielding_robustness.json.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from stats import cluster_t  # noqa: E402

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RNG = np.random.default_rng(20261029)
PCT = lambda v: 100.0 * (float(np.exp(v)) - 1.0)


def load() -> pd.DataFrame:
    d = pd.read_csv(os.path.join(ROOT, "results", "pooled_shielding.csv"))
    d["solo"] = d.concurrency < 0.1
    d["stratum"] = (d.run + "|" + d.model + "|" + d.ballast.astype(str) + "|" + np.floor(2 * np.log2(d.n_prompt)).astype(int).astype(str))
    return d


def cell_boot_median(d: pd.DataFrame, B: int = 1000) -> tuple[float, float, float]:
    cells = d.cell_id.unique()
    g = {c: d.dec_ratio.to_numpy()[d.cell_id.to_numpy() == c] for c in cells}
    est = float(np.median(d.dec_ratio))
    boots = [float(np.median(np.concatenate([g[c] for c in RNG.choice(cells, len(cells))]))) for _ in range(B)]
    return est, float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def s1_dose_response(solo: pd.DataFrame) -> dict:
    edges = [0, 8, 10, 12, 13, 14, 99]
    labels = ["<8", "8-10", "10-12", "12-13", "13-14", ">=14"]
    solo = solo.assign(band=pd.cut(solo.wired_max_gib, edges, labels=labels, right=False))
    rows, base = {}, None
    for lab in labels:
        g = solo[solo.band == lab]
        if len(g) < 5:
            rows[lab] = dict(n=int(len(g)), cells=int(g.cell_id.nunique()))
            continue
        med, lo, hi = cell_boot_median(g)
        base = base or med
        rows[lab] = dict(n=int(len(g)), cells=int(g.cell_id.nunique()), median=round(med, 4), lo=round(lo, 4), hi=round(hi, 4),
                         vs_lowest_pct=round(100 * (med / base - 1), 2))
    worst = max(abs(v["vs_lowest_pct"]) for v in rows.values() if "vs_lowest_pct" in v)
    return dict(bins=rows, max_abs_diff_vs_lowest_pct=worst, P1_pass=bool(worst <= 10.0))


def within_demean(d: pd.DataFrame, cols: list[str], by: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    g = d.groupby(by)
    y = (d.log_dec - g.log_dec.transform("mean")).to_numpy()
    X = np.column_stack([(d[c] - g[c].transform("mean")).to_numpy(float) for c in cols])
    return X, y, d.cell_id.to_numpy()


def fe_fit(d: pd.DataFrame, cols: list[str], by: str, B: int | None = None, ci=(2.5, 97.5)) -> dict:
    """OLS with one intercept per `by` (within transformation), cell-clustered (CR1) t interval over cells.
    `ci` gives the two percentiles of the interval, e.g. (5, 95) for the 90% interval used by the equivalence test."""
    X, y, cid = within_demean(d, cols, by)
    beta, lo, hi = cluster_t(X, y, cid, conf=(ci[1] - ci[0]) / 100.0)
    return {c: dict(pct=round(PCT(b), 3), lo=round(PCT(a), 3), hi=round(PCT(h), 3)) for c, b, a, h in zip(cols, beta, lo, hi)}


def varied(d: pd.DataFrame, by: str) -> pd.DataFrame:
    return d[d.groupby(by).press_warn.transform(lambda s: s.nunique() > 1)].reset_index(drop=True)


def s2_cell_fe(solo: pd.DataFrame) -> dict:
    cols = ["fg", "press_warn", "press_crit", "swap_k"]
    d = varied(solo, "cell_id")
    res = fe_fit(d, cols, "cell_id")
    w = res["press_warn"]
    return dict(requests=int(len(d)), cells=int(d.cell_id.nunique()), terms=res, P2_pass=bool(0.0 <= w["pct"] <= 5.0))


def s3_permutation(solo: pd.DataFrame, nperm: int = 10000) -> dict:
    d = varied(solo, "stratum")
    # keep strata that contain both labels
    d = d[d.groupby("stratum").press_warn.transform(lambda s: s.nunique() > 1)].sort_values("stratum").reset_index(drop=True)
    codes = pd.factorize(d.stratum)[0]
    y, lab = d.log_dec.to_numpy(), d.press_warn.to_numpy(float)
    ns = codes.max() + 1
    n = np.bincount(codes, minlength=ns).astype(float)

    def stat(labels):
        n1 = np.bincount(codes, weights=labels, minlength=ns)
        n0 = n - n1
        s1 = np.bincount(codes, weights=labels * y, minlength=ns)
        s0 = np.bincount(codes, weights=(1 - labels) * y, minlength=ns)
        ok = (n1 > 0) & (n0 > 0)
        w = (n1 * n0 / n)[ok]
        return float(np.sum(w * (s1[ok] / n1[ok] - s0[ok] / n0[ok])) / np.sum(w))

    obs = stat(lab)
    order0 = np.argsort(codes, kind="stable")
    lab_sorted = lab[order0]
    cnt = 0
    for _ in range(nperm):
        key = RNG.random(len(d))
        perm = np.lexsort((key, codes))               # random order inside each stratum
        shuffled = np.empty_like(lab)
        shuffled[perm] = lab_sorted                   # labels dealt out within strata
        cnt += stat(shuffled) >= obs
    return dict(strata=int(ns), requests=int(len(d)), observed_pct=round(PCT(obs), 3), p_one_sided=round((cnt + 1) / (nperm + 1), 5),
                permutations=nperm, P3_pass=bool((cnt + 1) / (nperm + 1) < 0.05))


def s4_tail(solo: pd.DataFrame, B: int = 1000) -> dict:
    d = solo[solo.groupby("stratum").press_warn.transform(lambda s: s.nunique() > 1)].copy()
    base = d[d.press_warn == 0].groupby("stratum").log_dec.median().rename("base")
    d = d.join(base, on="stratum").dropna(subset=["base"])
    d["rel"] = d.log_dec - d.base                    # decode ratio relative to the same stratum's no-pressure median
    cells = d.cell_id.unique()
    grp = {c: d[d.cell_id == c][["rel", "press_warn"]].to_numpy() for c in cells}

    def p95_ratio(arr):
        a, b = arr[arr[:, 1] == 1, 0], arr[arr[:, 1] == 0, 0]
        return float(np.exp(np.percentile(a, 95) - np.percentile(b, 95))) if len(a) >= 20 and len(b) >= 20 else np.nan

    est = p95_ratio(d[["rel", "press_warn"]].to_numpy())
    # A percentile ratio has no t interval; it uses a percentile bootstrap over cells (about 220 clusters, where the
    # undercoverage seen with five to eight seeds does not arise), with its own seed so it does not depend on other checks.
    rng = np.random.default_rng(20261029 + 4)
    boots = [p95_ratio(np.concatenate([grp[c] for c in rng.choice(cells, len(cells))])) for _ in range(B)]
    boots = np.array([b for b in boots if np.isfinite(b)])
    # also the plain medians for context
    return dict(requests=int(len(d)), cells=int(len(cells)), n_pressure=int((d.press_warn == 1).sum()), n_normal=int((d.press_warn == 0).sum()),
                p95_ratio_pressure_over_normal=round(est, 4), lo=round(float(np.percentile(boots, 2.5)), 4), hi=round(float(np.percentile(boots, 97.5)), 4),
                P4_pass=bool(est <= 1.15))


def s5_equivalence(solo: pd.DataFrame, margin_pct: float = 5.0) -> dict:
    cols = ["fg", "press_warn", "press_crit", "swap_k"]
    d = varied(solo, "run")
    r95 = fe_fit(d, cols, "run", B=1000, ci=(2.5, 97.5))          # reproduces the released interval (sanity check)
    r90 = fe_fit(d, cols, "run", B=1000, ci=(5, 95))              # TOST uses the 90% interval
    out = {}
    for c in ("press_warn", "press_crit"):
        lo, hi = r90[c]["lo"], r90[c]["hi"]
        out[c] = dict(est_pct=r95[c]["pct"], ci95=[r95[c]["lo"], r95[c]["hi"]], ci90=[lo, hi], equivalent_within_pct=bool(lo > -margin_pct and hi < margin_pct))
    return dict(margin_pct=margin_pct, families=int(d.run.nunique()), requests=int(len(d)), terms=out,
                P5_pass=bool(all(v["equivalent_within_pct"] for v in out.values())))


def s6_high_wired(d: pd.DataFrame) -> dict:
    cell = d.groupby("cell_id").agg(wired=("cell_wired_max_gib", "max"), n=("dec_ratio", "size"), med=("dec_ratio", "median"),
                                    warn=("press_warn", "max"), crit=("press_crit", "max"))
    out = {}
    for thr in (13.0, 14.0, 14.5):
        g = cell[cell.wired >= thr]
        out[f">={thr:g}"] = dict(cells=int(len(g)), requests=int(g.n.sum()), median_ratio=round(float(d[d.cell_id.isin(g.index)].dec_ratio.median()), 4) if len(g) else None,
                                 max_wired=round(float(g.wired.max()), 3) if len(g) else None)
    return dict(cells_total=int(len(cell)), highest_wired_in_a_completed_cell=round(float(cell.wired.max()), 3), by_threshold=out,
                note="cells that kernel-panicked have no rows here; the three panics (14.88-14.89 GiB) are in results/known_failures.json")


def main() -> None:
    d = load()
    solo = d[d.solo].reset_index(drop=True)
    print(f"requests {len(d)}, solo {len(solo)} in {solo.cell_id.nunique()} cells (post hoc, Amendment 18)")
    out = {}
    for name, fn, arg in (("S1_dose_response_wired", s1_dose_response, solo), ("S2_cell_fixed_effects", s2_cell_fe, solo),
                          ("S3_stratified_permutation", s3_permutation, solo), ("S4_tail_p95", s4_tail, solo),
                          ("S5_equivalence", s5_equivalence, solo), ("S6_high_wired_cells", s6_high_wired, d)):
        out[name] = fn(arg)
        print(f"\n{name}:\n{json.dumps(out[name], indent=1)}")
    json.dump(out, open(os.path.join(ROOT, "results", "shielding_robustness.json"), "w"), indent=1)
    print("\n-> results/shielding_robustness.json")


if __name__ == "__main__":
    main()
