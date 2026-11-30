"""POST HOC (PREREGISTRATION Amendment 26): baseline repeatability and equivalence margins for the shielding result.

(d) run-to-run variation of the isolated baseline: relative difference between the two repetitions of every calibration cell
    (results/calibration.json), and the per-request spread of solo no-pressure decode ratios (results/pooled_shielding.csv);
(e) smallest symmetric equivalence margin supported by the 90% intervals of the within-family pressure effects (TOST at alpha 0.05).
Reads only existing files; no hardware. Writes results/revision_noise.json.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "analysis"))
import shielding_robustness as sr  # noqa: E402


def calibration_repeatability() -> dict:
    cal = json.load(open(os.path.join(ROOT, "results", "calibration.json")))["models"]
    dec, pre = [], []
    for m, v in cal.items():
        by = {}
        for r in v["raw"]:
            by.setdefault(r["ctx"], []).append(r)
        for ctx, rs in by.items():
            if len(rs) == 2:
                dec.append(100 * abs(rs[0]["dec_ms"] - rs[1]["dec_ms"]) / np.mean([r["dec_ms"] for r in rs]))
                pre.append(100 * abs(rs[0]["prefill_tps"] - rs[1]["prefill_tps"]) / np.mean([r["prefill_tps"] for r in rs]))
    f = lambda a: dict(n=len(a), median_pct=round(float(np.median(a)), 2), p90_pct=round(float(np.percentile(a, 90)), 2), max_pct=round(float(np.max(a)), 2))
    return dict(decode_rep_to_rep=f(dec), prefill_rep_to_rep=f(pre))


def per_request_spread() -> dict:
    d = sr.load()
    solo = d[d.solo & (d.press_warn == 0) & (d.press_crit == 0)]
    r = solo.dec_ratio.to_numpy()
    q1, q2, q3 = np.percentile(r, [25, 50, 75])
    # spread within cells (what one cell's median must resolve), then the cell-clustered CI on the pooled median
    wc = solo.groupby("cell_id").dec_ratio.agg(lambda s: (np.percentile(s, 75) - np.percentile(s, 25)) / np.median(s) if len(s) >= 4 else np.nan).dropna()
    med, lo, hi = sr.cell_boot_median(solo)
    return dict(n_solo_no_pressure=int(len(r)), cells=int(solo.cell_id.nunique()), median_ratio=round(float(q2), 4),
                iqr_pct_of_median=round(100 * (q3 - q1) / q2, 2), median_within_cell_iqr_pct=round(100 * float(wc.median()), 2),
                pooled_median_cell_bootstrap_ci=[round(lo, 4), round(hi, 4)],
                note="the per-request spread is about twice the 2% pressure effect, so a single decode cannot resolve it; the effect is a shift in the population median, estimated within experiment families (where the isolated baseline cancels) with a cell-clustered interval")


def margins() -> dict:
    d = sr.load()
    solo = d[d.solo].reset_index(drop=True)
    dd = sr.varied(solo, "run")
    r90 = sr.fe_fit(dd, ["fg", "press_warn", "press_crit", "swap_k"], "run", B=2000, ci=(5, 95))
    out = {}
    for c in ("press_warn", "press_crit"):
        lo, hi = r90[c]["lo"], r90[c]["hi"]
        out[c] = dict(ci90=[lo, hi], smallest_symmetric_margin_pct=round(max(abs(lo), abs(hi)), 2))
    return out


if __name__ == "__main__":
    res = dict(calibration=calibration_repeatability(), per_request=per_request_spread(), equivalence_margins=margins())
    json.dump(res, open(os.path.join(ROOT, "results", "revision_noise.json"), "w"), indent=1)
    print(json.dumps(res, indent=1))
