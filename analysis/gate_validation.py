"""Retrospective validation of the wired-memory safety gate (umsched/safety.py) on every single-target hardware cell.

For each exp01-style cell (fixed models, target, context and ballast) we predict peak wired memory with the gate's own model, using the
cell's baseline (first wired sample minus the ballast just wired), and compare with the peak wired memory actually recorded in the cell.
The three panic configurations (results/known_failures.json) are evaluated with the median baseline of the other cells. Writes
results/gate_validation.csv and prints the summary the paper quotes.
"""
from __future__ import annotations

import glob
import json
import os
import statistics
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from umsched import safety  # noqa: E402

GIB = float(1 << 30)
RUNS = ("exp01_gate1_degraded_*", "exp01_esc_b*", "exp01_cliff_uncensored_*", "exp01_recipe_fp16_*", "exp01_recipe_kv8_s2048_*")


def main() -> None:
    rows = []
    for pat in RUNS:
        for run in sorted(glob.glob(os.path.join(ROOT, "results", "raw", pat))):
            for cell in sorted(glob.glob(os.path.join(run, "*", "meta.json"))):
                m = json.load(open(cell))
                hp = os.path.join(os.path.dirname(cell), "host.csv")
                if not os.path.exists(hp):
                    continue
                h = pd.read_csv(hp)
                if h.empty:
                    continue
                b = float(m.get("ballast_gib", 0.0))
                base = h.wired.iloc[0] / GIB - b
                kw = dict(kv_bits=m.get("kv_bits") or 16, prefill_step=m.get("prefill_step") or 2048)
                pred = safety.predict_wired_gib(m["models"], m["target"], m["ctx"], m["gen"], b, now_wired_gib=base, margin_gib=0.0, **kw)
                rows.append(dict(run=os.path.basename(run), cell=m["cell"], ballast=b, ctx=m["ctx"], kv_bits=kw["kv_bits"],
                                 n_models=len(m["models"]), baseline_gib=base, observed_peak_gib=h.wired.max() / GIB,
                                 predicted_gib=pred, gate_value_gib=pred + safety.MARGIN_GIB, panic=False,
                                 completed=not m.get("aborted") and not m.get("cell_error")))
    d = pd.DataFrame(rows)
    base_med = float(d.baseline_gib.median())
    for k in json.load(open(os.path.join(ROOT, "results", "known_failures.json"))):
        models = k.get("models") or ["router", "extractor", "summarizer", "reasoner"]
        pred = safety.predict_wired_gib(models, k["target"], k["ctx"], 64, k["ballast_gib"], kv_bits=k.get("kv_bits") or 16,
                                        prefill_step=k.get("prefill_step") or 2048, now_wired_gib=base_med, margin_gib=0.0)
        rows.append(dict(run="known_failures", cell=k["experiment"], ballast=k["ballast_gib"], ctx=k["ctx"], kv_bits=k.get("kv_bits") or 16,
                         n_models=len(models), baseline_gib=base_med, observed_peak_gib=k["wired_gib_at_panic"], predicted_gib=pred,
                         gate_value_gib=pred + safety.MARGIN_GIB, panic=True, completed=False))
    d = pd.DataFrame(rows)
    d["error_gib"] = d.predicted_gib - d.observed_peak_gib
    d["refused"] = (d.gate_value_gib > safety.WIRED_CEILING_GIB) | (d.ctx > safety.FIT_CTX_MAX)
    out = os.path.join(ROOT, "results", "gate_validation.csv")
    d.to_csv(out, index=False)
    ok = d[~d.panic]
    print(f"single-target cells: {len(ok)} (ballast {ok.ballast.min():g}-{ok.ballast.max():g} GiB, contexts {sorted(ok.ctx.unique())})")
    print(f"prediction error (predicted - observed peak wired, before the 1 GiB margin): median {ok.error_gib.median():+.2f} GiB, "
          f"range {ok.error_gib.min():+.2f} to {ok.error_gib.max():+.2f}; under-predicted in {int((ok.error_gib < 0).sum())}/{len(ok)} cells; "
          f"under-prediction never beyond {-min(0, ok.error_gib.min()):.2f} GiB, inside the 1 GiB margin: {bool(ok.error_gib.min() > -safety.MARGIN_GIB)}")
    print(f"gate at {safety.WIRED_CEILING_GIB:g} GiB: refuses {int(ok.refused.sum())}/{len(ok)} cells that ran without a panic "
          f"(observed peak wired of the refused: {ok[ok.refused].observed_peak_gib.min() if ok.refused.any() else float('nan'):.2f}-"
          f"{ok[ok.refused].observed_peak_gib.max() if ok.refused.any() else float('nan'):.2f} GiB); admits every cell whose observed peak was below "
          f"{ok[ok.refused].observed_peak_gib.min() if ok.refused.any() else float('nan'):.2f} GiB: "
          f"{bool((~ok[ok.observed_peak_gib < (ok[ok.refused].observed_peak_gib.min() if ok.refused.any() else 99)].refused).all())}")
    pn = d[d.panic]
    print("panic configurations: " + "; ".join(f"{r.cell} predicted {r.predicted_gib:.2f} (+margin {r.gate_value_gib:.2f}) observed {r.observed_peak_gib:.2f} "
                                               f"refused={r.refused}" for r in pn.itertuples()))
    print("->", out)


if __name__ == "__main__":
    main()
