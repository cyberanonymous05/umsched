"""Summaries + figure for the simulation study (held-out seeds). Always labelled SIMULATION."""
from __future__ import annotations

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "analysis"))
from policy_summary import boot_ci  # noqa: E402
from stats import paired_compare  # noqa: E402
from plot_policies import STYLE  # noqa: E402


def main(path: str) -> None:
    d = pd.read_csv(path)
    out = os.path.splitext(path)[0]
    g = d.groupby(["fail_rho", "cap_gib", "policy"]).agg(slo=("slo_attain", "mean"), crash=("crashed", "mean"),
                                                         p95=("ttft_p95_ms", "mean"), shed=("shed", "sum"),
                                                         quant=("frac_quant", "mean"), trunc=("frac_trunc", "mean")).round(3)
    g.to_csv(out + "_agg.csv")
    # pooled across scenarios: mean SLO, worst scenario, crash probability, paired comparison of tuned vs each baseline
    pooled = d.groupby("policy").agg(slo=("slo_attain", "mean"), worst=("slo_attain", "min"), crash=("crashed", "mean"),
                                     p95_ms=("ttft_p95_ms", "mean")).round(3).sort_values("slo", ascending=False)
    pooled.to_csv(out + "_pooled.csv")
    print("SIMULATION (held-out seeds), pooled over capacities x crash thresholds:")
    print(pooled.to_string())
    rows = []
    d["ctx_id"] = d.cap_gib.astype(str) + "_" + d.fail_rho.astype(str)
    for base in [p for p in d.policy.unique() if p != "pressure_aware_tuned"]:
        sub = d[d.policy.isin(["pressure_aware_tuned", base])].copy()
        sub["ballast"] = sub.ctx_id; sub["load"] = 1
        c = paired_compare(sub, "pressure_aware_tuned", base, "slo_attain", by=("ballast", "load"))
        rows.append(dict(baseline=base, scenarios=len(c), mean_diff=c.mean_diff.mean(),
                         scen_tuned_better=int((c.mean_diff > 0.0001).sum()), scen_tuned_worse=int((c.mean_diff < -0.0001).sum()),
                         min_p=float(c.wilcoxon_p.min()) if c.wilcoxon_p.notna().any() else np.nan))
    cmp = pd.DataFrame(rows).round(4)
    cmp.to_csv(out + "_paired.csv", index=False)
    print("\npaired (tuned - baseline), per scenario:")
    print(cmp.to_string(index=False))
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4), sharey=True)
    for a, fr in zip(ax, sorted(d.fail_rho.unique())):
        for pol, gp in d[d.fail_rho == fr].groupby("policy"):
            c, mk = STYLE.get(pol, ("k", "o"))
            m = gp.groupby("cap_gib").slo_attain.mean()
            a.plot(m.index, m.values, color=c, marker=mk, label=pol, lw=1.2)
        a.set_title(f"simulated crash at rho>{fr}"); a.set_xlabel("capacity (GiB)"); a.grid(alpha=.3)
    ax[0].set_ylabel("SLO attainment (crash = lost)"); ax[0].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(out + "_fig.png", dpi=170)
    print("->", out + "_fig.png")


if __name__ == "__main__":
    main(sys.argv[1])
