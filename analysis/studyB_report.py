"""Study B verdict (PREREGISTRATION Amendment 8): adaptive residency vs episodic foreground demand, real Chrome probe.

Pairs = (seed, load) with identical traces across policies. Win condition H-B (ALL must hold):
 (a) ar_tuned cuts pulse-ON Chrome p95 vs unmanaged by >= 30% (mean of per-pair relative reductions) with exact Wilcoxon p < 0.05;
 (b) ar_tuned stack SLO non-inferior: lower end of the 95% bootstrap CI of the paired difference vs unmanaged >= -0.07;
 (c) ar_tuned SLO beats lod_3.6 by >= 0.03 (paired mean) while keeping >= 70% of lod_3.6's Chrome-p95 reduction.
usage: studyB_report.py <heldout run dir containing cells.csv>
"""
from __future__ import annotations

import json
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from policy_summary import boot_ci  # noqa: E402
from plot_policies import STYLE  # noqa: E402

STYLE.update({"ar_tuned": ("#d62728", "s"), "ar_tuned_kv8": ("#ff7f0e", "P"), "lod_3.6": ("#e377c2", "*"), "idle": ("#000000", "x")})


def pair_table(d: pd.DataFrame, a: str, b: str, metric: str) -> pd.DataFrame:
    pa = d[d.policy == a].set_index(["seed", "load"])[metric]
    pb = d[d.policy == b].set_index(["seed", "load"])[metric]
    idx = pa.index.intersection(pb.index)
    return pd.DataFrame({"a": pa.loc[idx], "b": pb.loc[idx]}).dropna()


def main(run: str) -> None:
    d = pd.read_csv(os.path.join(run, "cells.csv"))
    out = {}
    # Amendment 11: the two loads of a seed replay the same trace segment, so SEEDS are the independent units;
    # (seed, load) pairs are averaged within a seed before any test or interval.
    def rel_red(a, b):
        t = pair_table(d, a, b, "c_on_p95")
        return (1 - t.a / t.b).groupby(level="seed").mean(), t.groupby(level="seed").mean()
    ra, ta = rel_red("ar_tuned", "unmanaged")
    pa = float(stats.wilcoxon(ta.a - ta.b).pvalue) if len(ta) >= 6 and np.any(ta.a != ta.b) else float("nan")
    out["a"] = dict(n_seeds=len(ta), mean_rel_reduction=float(ra.mean()), p=pa, ar_c_on_p95=float(ta.a.mean()), unm_c_on_p95=float(ta.b.mean()),
                    ok=bool(len(ta) >= 6 and ra.mean() >= 0.30 and np.isfinite(pa) and pa < 0.05))
    ts = pair_table(d, "ar_tuned", "unmanaged", "slo_attain").groupby(level="seed").mean()
    dd = (ts.a - ts.b).to_numpy()
    lo, hi = boot_ci(dd)
    out["b"] = dict(n_seeds=len(ts), mean_dslo=float(dd.mean()), ci_lo=float(lo), ci_hi=float(hi), ok=bool(lo >= -0.07))
    t2 = pair_table(d, "ar_tuned", "lod_3.6", "slo_attain").groupby(level="seed").mean()
    rl, _ = rel_red("lod_3.6", "unmanaged")
    out["c"] = dict(n_seeds=len(t2), dslo_vs_lod=float((t2.a - t2.b).mean()), ar_red=float(ra.mean()), lod_red=float(rl.mean()),
                    ok=bool((t2.a - t2.b).mean() >= 0.03 and ra.mean() >= 0.7 * rl.mean()))
    out["verdict"] = "H-B SUPPORTED" if all(out[k]["ok"] for k in "abc") else "H-B NOT SUPPORTED (failed: " + ",".join(k for k in "abc" if not out[k]["ok"]) + ")"
    # descriptive table, all policies
    g = d.groupby("policy").agg(n=("seed", "count"), slo=("slo_attain", "mean"), slo_on=("slo_on", "mean"), slo_off=("slo_off", "mean"),
                                c_on_p50=("c_on_p50", "mean"), c_on_p95=("c_on_p95", "mean"), c_off_p50=("c_off_p50", "mean"),
                                c_fail=("c_fail", "sum"), swapouts=("swapouts", "mean"), shed=("shed", "sum"), aborted=("aborted", "sum")).round(3)
    secondary = {}
    if (d.policy == "ar_tuned_kv8").any():
        t8 = pair_table(d, "ar_tuned_kv8", "unmanaged", "c_on_p95")
        s8 = pair_table(d, "ar_tuned_kv8", "unmanaged", "slo_attain")
        secondary["ar_tuned_kv8"] = dict(mean_rel_reduction=float((1 - t8.a / t8.b).mean()), mean_dslo=float((s8.a - s8.b).mean()))
    print(g.to_string()); print(json.dumps(out, indent=1)); print(secondary)
    json.dump(dict(verdict=out, secondary=secondary, table=g.reset_index().to_dict("records")), open(os.path.join(run, "studyB_verdict.json"), "w"), indent=1)
    fig, ax = plt.subplots(1, 2, figsize=(9, 3.6))
    for pol, gp in d.groupby("policy"):
        c, mk = STYLE.get(pol, ("k", "o"))
        x, y = gp.c_on_p95.to_numpy(float), gp.slo_attain.to_numpy(float)
        ok = np.isfinite(x) & np.isfinite(y)
        if ok.any() and pol != "idle":
            xl, xh = boot_ci(x[ok]); yl, yh = boot_ci(y[ok])
            ax[0].errorbar(x[ok].mean(), y[ok].mean(), xerr=[[x[ok].mean() - xl], [xh - x[ok].mean()]], yerr=[[y[ok].mean() - yl], [yh - y[ok].mean()]],
                           color=c, marker=mk, ms=7, capsize=2, label=pol)
    ax[0].set_xlabel("app-launch p95 during pulse-ON (s)"); ax[0].set_ylabel("stack SLO attainment"); ax[0].grid(alpha=.3); ax[0].legend(fontsize=7)
    pols = list(d.groupby("policy").groups)
    for i, pol in enumerate(pols):
        gp = d[d.policy == pol]
        c, _ = STYLE.get(pol, ("k", "o"))
        ax[1].bar(i, gp.c_on_p50.mean(), color=c, alpha=.8)
    ax[1].set_xticks(range(len(pols))); ax[1].set_xticklabels(pols, rotation=40, ha="right", fontsize=6); ax[1].set_ylim(0.6, 0.95)
    ax[1].set_ylabel("app-launch p50 during pulse-ON (s)"); ax[1].grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(run, "fig_studyB.png"), dpi=170)
    print("->", os.path.join(run, "fig_studyB.png"))


if __name__ == "__main__":
    main(sys.argv[1])
