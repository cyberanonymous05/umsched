"""Study B tuning rule (PREREGISTRATION Amendment 8): choose the AdaptiveResidency config on TUNING seeds only.

Qualify: paired mean SLO loss vs unmanaged <= 0.05. Among qualifiers pick the largest mean relative reduction of pulse-ON Chrome p95
(1 - c_on_p95 / c_on_p95_unmanaged); ties within 0.02 -> higher mean SLO. Writes results/selected_variant_ar.frozen.json, or
results/studyB_no_qualifier.flag if nothing qualifies (held-out AR cells are then skipped and H-B is reported as failed).
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CONF = {"ar_b2.8_x10": (2.8, 10.0), "ar_b2.8_x30": (2.8, 30.0), "ar_b3.2_x10": (3.2, 10.0), "ar_b3.2_x30": (3.2, 30.0),
        "ar_b3.6_x10": (3.6, 10.0), "ar_b3.6_x30": (3.6, 30.0)}

if __name__ == "__main__":
    run = sys.argv[1]
    d = pd.read_csv(os.path.join(run, "cells.csv"))
    base = d[d.policy == "unmanaged"].set_index("seed")
    rows = []
    for name in CONF:
        x = d[d.policy == name].set_index("seed")
        idx = x.index.intersection(base.index)
        if len(idx) == 0:
            continue
        dslo = (x.loc[idx].slo_attain - base.loc[idx].slo_attain).mean()
        red = (1 - x.loc[idx].c_on_p95 / base.loc[idx].c_on_p95).mean()
        rows.append(dict(config=name, n=len(idx), dslo=dslo, reduction=red, slo=x.loc[idx].slo_attain.mean(),
                         c_on_p95=x.loc[idx].c_on_p95.mean(), qualifies=bool(dslo >= -0.05)))
    t = pd.DataFrame(rows)
    print(t.round(4).to_string(index=False))
    flag = os.path.join(ROOT, "results", "studyB_no_qualifier.flag")
    if os.path.exists(flag):
        os.remove(flag)
    q = t[t.qualifies]
    if q.empty:
        open(flag, "w").write("no tuning config met dSLO >= -0.05\n")
        print("NO QUALIFIER")
        sys.exit(0)
    top = q.reduction.max()
    near = q[q.reduction >= top - 0.02].sort_values("slo", ascending=False)
    best = near.iloc[0]
    b, x = CONF[best.config]
    json.dump({"selected": best.config, "params": {"budget_gib": b, "exit_s": x}, "tuning_run": os.path.basename(run),
               "tuning_table": t.round(4).to_dict("records")}, open(os.path.join(ROOT, "results", "selected_variant_ar.frozen.json"), "w"), indent=1)
    print("SELECTED", best.config)
