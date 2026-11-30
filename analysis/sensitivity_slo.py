"""Sensitivity of the held-out hardware conclusions to the SLO definition (reviewer question: is the factor 3 arbitrary?).

Recomputes SLO attainment with TTFT <= max(floor, K x isolated prefill) for K in {2, 3, 5} (floors x{0.5,1,2} as a second axis),
then repeats the paired comparison vs unmanaged over the 10 (seed, load) pairs. Cells: exp03_heldout_hw_merged composition (original
cells, window/static replaced by the fixed reruns). Output: results/sensitivity_slo.csv.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from umsched.policies import PREFILL_TPS, SLO_TTFT_S  # noqa: E402

RAW = os.path.join(ROOT, "results", "raw")
SUPERSEDED = {"window4096", "static_partition"}


def cell_dirs():
    for run, only in (("exp03_heldout_hw", None), ("exp03_heldout_hw_fixwin", SUPERSEDED)):
        for c in sorted(os.listdir(os.path.join(RAW, run))):
            p = os.path.join(RAW, run, c)
            if not os.path.exists(os.path.join(p, "meta.json")):
                continue
            pol = c.split("_", 3)[-1]
            if only is None and pol in SUPERSEDED:
                continue
            if only is not None and pol not in only:
                continue
            yield p


def slo(res, offered, k, floor_mult):
    good = 0
    for r in res:
        if r["error"] or not r["t_first"]:
            continue
        lim = max(SLO_TTFT_S[r["model"]] * floor_mult, k * r["n_prompt"] / PREFILL_TPS[r["model"]])
        good += (r["t_first"] - r["t_arrival"]) <= lim
    return good / max(1, offered)


def main() -> None:
    rows = []
    for p in cell_dirs():
        m = json.load(open(os.path.join(p, "meta.json"))); res = json.load(open(os.path.join(p, "results.json")))
        for k in (2.0, 3.0, 5.0):
            for fm in (0.5, 1.0, 2.0):
                rows.append(dict(policy=m["policy"], seed=m["seed"], load=m["load"], k=k, floor_mult=fm, slo=slo(res, m["n_requests"], k, fm)))
    d = pd.DataFrame(rows)
    out = []
    for (k, fm), g in d.groupby(["k", "floor_mult"]):
        piv = g.pivot_table(index=["seed", "load"], columns="policy", values="slo")
        row = dict(k=k, floor_mult=fm, unmanaged=piv["unmanaged"].mean())
        for pol in ["pressure_aware_tuned", "load_on_demand", "edf_cap2", "fixedkv8"]:
            diff = (piv[pol] - piv["unmanaged"]).to_numpy()
            row[f"{pol}_diff"] = diff.mean()
            row[f"{pol}_p"] = float(stats.wilcoxon(diff).pvalue) if np.any(diff != 0) else np.nan
        best_base = max(piv[c].mean() for c in piv.columns if c not in ("pressure_aware_tuned", "pressure_aware"))
        row["best_baseline"] = best_base; row["controller"] = piv["pressure_aware_tuned"].mean()
        row["gate2_win"] = bool(row["controller"] - best_base >= 0.15)
        out.append(row)
    t = pd.DataFrame(out).round(4)
    t.to_csv(os.path.join(ROOT, "results", "sensitivity_slo.csv"), index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(t.to_string(index=False))


if __name__ == "__main__":
    main()
