"""SLO attainment vs collateral damage to a co-resident foreground app (exploratory, Amendment 2).

x = victim cold-memory access p99 (ms, log), y = SLO attainment. One point per policy = mean over cells, bars = bootstrap 95% CI.
usage: victim_pareto.py <run_dir_with_cells.csv> [more run dirs ...]
"""
from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from policy_summary import boot_ci  # noqa: E402
from plot_policies import STYLE  # noqa: E402


def main(runs: list[str]) -> None:
    df = pd.concat([pd.read_csv(os.path.join(r, "cells.csv")) for r in runs], ignore_index=True)
    df = df[df.v_cold_p99_ms.notna()]
    agg = df.groupby(["ballast", "load", "policy"]).agg(
        n=("seed", "count"), slo=("slo_attain", "mean"), v_cold=("v_cold_p99_ms", "mean"), v_hot=("v_hot_p99_ms", "mean"),
        v_gt5=("v_cold_gt5ms", "mean"), swapouts=("swapouts", "mean"), p95=("ttft_p95", "mean")).round(4).reset_index()
    out = os.path.join(runs[0], "victim_pareto.csv")
    agg.to_csv(out, index=False)
    print(agg.to_string(index=False))
    for (b, l), g in df.groupby(["ballast", "load"]):
        fig, ax = plt.subplots(figsize=(4.6, 3.6))
        for pol, gp in g.groupby("policy"):
            c, mk = STYLE.get(pol, ("k", "o"))
            x, y = gp.v_cold_p99_ms.to_numpy(float), gp.slo_attain.to_numpy(float)
            xl, xh = boot_ci(x); yl, yh = boot_ci(y)
            ax.errorbar(x.mean(), y.mean(), xerr=[[x.mean() - xl], [xh - x.mean()]], yerr=[[y.mean() - yl], [yh - y.mean()]],
                        color=c, marker=mk, ms=6, capsize=2, lw=.8, label=pol)
        ax.set_xscale("log"); ax.set_xlabel("victim cold-access p99 (ms)"); ax.set_ylabel("SLO attainment")
        ax.set_title(f"ballast {b:g} GiB, load x{l:g}", fontsize=9); ax.grid(alpha=.3); ax.legend(fontsize=6)
        fig.tight_layout(); fig.savefig(os.path.join(runs[0], f"fig_victim_pareto_b{b:g}_l{l:g}.png"), dpi=170); plt.close(fig)
    print("->", out)


if __name__ == "__main__":
    main(sys.argv[1:])
