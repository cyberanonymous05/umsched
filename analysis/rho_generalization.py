"""Does latency depend on demand/capacity (rho), or on which configuration produced it? (Exp 11, exploratory.)

For every cell we compute the realised rho = demand / (available RAM after the ballast was wired) and the decode latency
and TTFT relative to the SAME (mix, ctx) measured at its lowest rho. If the characterisation generalises along rho, cells
from different mixes and context lengths that share a rho should share a latency ratio, and no cell at rho <= 1.05 should
reach the Gate-1 cliff thresholds (>= 3x mean or >= 5x p95).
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
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "analysis"))
from summarize import load_cells  # noqa: E402

GIB = 2**30


def main() -> None:
    runs = sorted(glob.glob(os.path.join(ROOT, "results", "raw", "exp11_rho_*")))
    if not runs:
        print("no exp11 run yet")
        return
    rows = []
    for run in runs:
        df = load_cells(run)
        for cell_dir in sorted(glob.glob(os.path.join(run, "*"))):
            mp = os.path.join(cell_dir, "meta.json")
            if not os.path.exists(mp):
                continue
            m = json.load(open(mp))
            sub = df[df.cell == m["cell"]]
            ok = sub[sub.error.fillna("").astype(str).str.len() == 0]
            cap = (m.get("avail_after_ballast") or 0) / GIB
            rows.append(dict(cell=m["cell"], mix=m["mix"], n_models=len(m["models"]), target=m["target"], ctx=m["ctx"],
                             ballast=m["ballast_gib"], demand=m["demand_gib"], rho_pred=m["rho_pred"],
                             rho_real=m["demand_gib"] / cap if cap else np.nan, order=m.get("order"),
                             thermal=m.get("thermal_start"), n_ok=len(ok),
                             dec_ms=ok.dec_ms_mean.mean() if len(ok) else np.nan,
                             dec_p95=ok.dec_ms_p95.mean() if len(ok) else np.nan,
                             ttft_s=ok.ttft_ms.mean() / 1e3 if len(ok) else np.nan,
                             swap_gib=sub.swap_max_gib.max() if len(sub) else np.nan,
                             aborted=bool(m.get("aborted")), err=bool(m.get("cell_error")) or len(ok) == 0))
    t = pd.DataFrame(rows).sort_values(["mix", "ctx", "rho_real"])
    base = t[~t.err].groupby(["mix", "ctx"]).agg(dec0=("dec_ms", "min"), p950=("dec_p95", "min"), ttft0=("ttft_s", "min"))
    t = t.merge(base, on=["mix", "ctx"], how="left")
    t["dec_ratio"] = t.dec_ms / t.dec0
    t["p95_ratio"] = t.dec_p95 / t.p950
    t["ttft_ratio"] = t.ttft_s / t.ttft0
    pd.set_option("display.width", 240)
    print(t[["cell", "mix", "ctx", "ballast", "demand", "rho_real", "dec_ms", "dec_ratio", "p95_ratio", "ttft_ratio",
             "swap_gib", "aborted", "err"]].round(3).to_string(index=False))
    good = t[~t.err & t.dec_ratio.notna()]
    cliff = good[(good.dec_ratio >= 3) | (good.p95_ratio >= 5)]
    print(f"\ncells: {len(t)} ({int(t.err.sum())} failed/aborted); rho range {good.rho_real.min():.2f}-{good.rho_real.max():.2f}")
    print(f"cells meeting the Gate-1 cliff thresholds (>=3x mean or >=5x p95): {len(cliff)}")
    print(f"decode ratio: median {good.dec_ratio.median():.3f}, max {good.dec_ratio.max():.3f}; "
          f"TTFT ratio: median {good.ttft_ratio.median():.3f}, max {good.ttft_ratio.max():.3f}")
    if len(good) > 3:
        sl, ic, r, p, se = stats.linregress(good.rho_real, good.dec_ratio)
        print(f"decode ratio vs rho: slope {sl:+.3f} per unit rho (p={p:.3f}, R^2={r**2:.3f})")
        # does the mix explain anything beyond rho?
        resid = good.dec_ratio - (ic + sl * good.rho_real)
        groups = [resid[good.mix == mk].to_numpy() for mk in good.mix.unique() if (good.mix == mk).sum() > 1]
        if len(groups) > 1:
            f, pf = stats.f_oneway(*groups)
            print(f"residual decode ratio by mix (after removing rho): one-way ANOVA p={pf:.3f} "
                  f"(high p = the mix adds nothing beyond rho)")
        so, po = stats.spearmanr(good["order"], good.dec_ratio)
        print(f"decode ratio vs run order (thermal/battery drift check): Spearman {so:+.3f}, p={po:.3f}")
    t.to_csv(os.path.join(ROOT, "results", "rho_generalization.csv"), index=False)
    fig, ax = plt.subplots(1, 2, figsize=(7.2, 2.8))
    marks = {"m1": "o", "m2": "s", "m3": "^", "m4": "D"}
    for mk, g in good.groupby("mix"):
        ax[0].scatter(g.rho_real, g.dec_ratio, marker=marks.get(mk, "o"), s=26, label=f"{mk} ({int(g.n_models.iloc[0])} models)")
        ax[1].scatter(g.rho_real, g.swap_gib, marker=marks.get(mk, "o"), s=26)
    ax[0].axhline(1, color="k", lw=.6); ax[0].set_ylabel("decode latency / best at same (mix, ctx)")
    ax[1].set_ylabel("peak swap in use (GiB)")
    for a in ax:
        a.set_xlabel(r"demand / capacity  $\rho$"); a.grid(alpha=.3)
    ax[0].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(os.path.join(ROOT, "paper", "figs", "rho_generalization.pdf")); plt.close(fig)
    print("-> paper/figs/rho_generalization.pdf")


if __name__ == "__main__":
    main()
