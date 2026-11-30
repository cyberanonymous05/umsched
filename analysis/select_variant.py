"""Pick the proposed-controller variant on TUNING seeds only (rule fixed here, before seeing results):
maximise mean SLO attainment over all tuning cells; ties within 0.01 -> fewer errors+aborts, then higher goodput.
Writes results/selected_variant.json, which `pressure_aware_tuned` in umsched.policies reads."""
from __future__ import annotations

import json
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CANDIDATES = ["pressure_aware", "pa_overdue", "pa_overdue_m50", "pa_overdue_m25", "pa_overdue_m50_k4"]

if __name__ == "__main__":
    df = pd.read_csv(os.path.join(sys.argv[1], "cells.csv"))
    d = df[df.policy.isin(CANDIDATES)]
    g = d.groupby("policy").agg(slo=("slo_attain", "mean"), bad=("errors", "sum"), ab=("aborted", "sum"),
                                goodput=("goodput_tps", "mean"), n=("seed", "count")).reset_index()
    g["bad"] = g.bad + g.ab
    top = g.slo.max()
    near = g[g.slo >= top - 0.01].sort_values(["bad", "goodput"], ascending=[True, False])
    pick = near.iloc[0].policy
    print(g.round(3).to_string(index=False))
    print("SELECTED:", pick)
    ref = df[df.policy == "unmanaged"].slo_attain.mean()
    json.dump({"selected": pick, "tuning_run": os.path.basename(sys.argv[1]), "tuning_slo": g.set_index("policy").slo.to_dict(),
               "unmanaged_tuning_slo": float(ref)}, open(os.path.join(ROOT, "results", "selected_variant.json"), "w"), indent=1)
