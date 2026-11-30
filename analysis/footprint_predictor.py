"""Footprint-predictor study (PREREGISTRATION Amendment 9): peak memory per request, learned vs analytic.

Per-request measured peak (mx.get_peak_memory in the worker; includes resident weights) is predicted as
    peak = weights_m + c0[m,bits] + c1[m,bits] * tokens/1000,   tokens = n_prompt + n_gen  (full-cache requests only)
fit by OLS per (model, KV bits) on exp03_gate1b + exp03_explore_* + exp01 data and tested on exp03_heldout_hw.
Baseline = the analytic model used by the frozen controller (umsched.policies.est_bytes, 16-bit and 8-bit formulas).
"""
from __future__ import annotations

import glob
import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from umsched.models import STACK  # noqa: E402
from umsched.policies import ACT_GIB, WEIGHTS_GIB  # noqa: E402

GIB = 2**30
TRAIN = ["exp03_gate1b", "exp03_explore_b4", "exp03_explore_b5", "exp01_gate1_degraded_*", "exp01_esc_*", "exp01_cliff_uncensored_*"]
TEST = ["exp03_heldout_hw"]


def requests(patterns: list[str]) -> pd.DataFrame:
    rows = []
    for pat in patterns:
        for cell in glob.glob(os.path.join(ROOT, "results", "raw", pat, "*")):
            rp, mp = os.path.join(cell, "results.json"), os.path.join(cell, "meta.json")
            if not (os.path.exists(rp) and os.path.exists(mp)):
                continue
            for x in json.load(open(rp)):
                if x["error"] or x.get("max_kv_size") or not x["tok_t"]:
                    continue
                rows.append(dict(model=x["model"], bits=x["kv_bits"] or 16, tokens=x["n_prompt"] + x["n_gen_done"], peak=x["peak_gb"]))
    return pd.DataFrame(rows)


def analytic(df: pd.DataFrame) -> np.ndarray:
    kv = np.array([STACK[m].kv_bytes_per_token(b) for m, b in zip(df.model, df.bits)])
    return np.array([WEIGHTS_GIB[m] + ACT_GIB[m] for m in df.model]) + df.tokens.to_numpy() * kv / GIB


def main() -> None:
    tr, te = requests(TRAIN), requests(TEST)
    print(f"train requests {len(tr)}, test requests {len(te)}")
    def feats(x, deg):                       # x = tokens/1000; degree 1 = linear, 2 = + quadratic
        return np.vstack([x ** k for k in range(deg + 1)]).T

    params = {}
    rng = np.random.default_rng(0)
    for (m, b), g in tr.groupby(["model", "bits"]):
        if len(g) < 20:
            continue
        x, y = g.tokens.to_numpy() / 1000.0, g.peak.to_numpy() - WEIGHTS_GIB[m]
        best = None
        for deg in (1, 2):                   # degree chosen by 5-fold CV on TRAIN data only (median abs error)
            folds = np.array_split(rng.permutation(len(x)), 5)
            errs = []
            for f in folds:
                msk = np.ones(len(x), bool); msk[f] = False
                c, *_ = np.linalg.lstsq(feats(x[msk], deg), y[msk], rcond=None)
                errs.append(np.abs(feats(x[f], deg) @ c - y[f]))
            cv = float(np.median(np.concatenate(errs)))
            if best is None or cv < best[0] - 1e-4:
                best = (cv, deg)
        deg = best[1]
        c, *_ = np.linalg.lstsq(feats(x, deg), y, rcond=None)
        params[f"{m}|{b}"] = dict(coef=[float(v) for v in c], deg=deg, cv_median_abs=best[0], n=int(len(g)))

    def learned(df):
        out = []
        for m, b, t in zip(df.model, df.bits, df.tokens):
            p = params.get(f"{m}|{b}") or params.get(f"{m}|16")
            out.append(WEIGHTS_GIB[m] + float(feats(np.array([t / 1000.0]), p["deg"])[0] @ np.array(p["coef"])))
        return np.array(out)
    te = te.assign(pred_learned=learned(te), pred_analytic=analytic(te))
    te["err_l"] = te.pred_learned - te.peak
    te["err_a"] = te.pred_analytic - te.peak
    te.to_csv(os.path.join(ROOT, "results", "footprint_test_errors.csv"), index=False)
    def summ(e):
        return dict(median_abs=float(np.median(np.abs(e))), p95_abs=float(np.percentile(np.abs(e), 95)), bias=float(np.mean(e)),
                    under_p95=float(np.percentile(-e, 95)))
    rows = []
    for name, col in (("analytic (controller)", "err_a"), ("learned (this study)", "err_l")):
        for key, g in [("ALL", te)] + [(m, te[te.model == m]) for m in STACK] + [(f"bits={b}", te[te.bits == b]) for b in (16, 8)]:
            if len(g):
                rows.append(dict(predictor=name, subset=key, n=len(g), **summ(g[col].to_numpy())))
    out = pd.DataFrame(rows).round(3)
    pd.set_option("display.width", 200)
    print(out.to_string(index=False))
    out.to_csv(os.path.join(ROOT, "results", "footprint_predictor_eval.csv"), index=False)
    json.dump(params, open(os.path.join(ROOT, "results", "footprint_model.json"), "w"), indent=1)
    # R^2 of peak-over-weights on tokens (learned), heldout
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True)
    for a, col, t in zip(ax, ("pred_analytic", "pred_learned"), ("analytic (controller)", "learned")):
        for b, c in ((16, "C0"), (8, "C3")):
            g = te[te.bits == b]
            a.scatter(g[col], g.peak, s=5, alpha=.35, color=c, label=f"{b}-bit KV")
        lim = [0, max(te.peak.max(), te[col].max()) * 1.05]
        a.plot(lim, lim, "k--", lw=.8); a.set_xlabel("predicted peak (GiB)"); a.set_title(t, fontsize=9); a.grid(alpha=.3)
    ax[0].set_ylabel("measured peak (GiB), held-out"); ax[0].legend(fontsize=7)
    fig.tight_layout(); fig.savefig(os.path.join(ROOT, "results", "fig_footprint_predictor.png"), dpi=170)
    print("->", os.path.join(ROOT, "results", "fig_footprint_predictor.png"))


if __name__ == "__main__":
    main()
