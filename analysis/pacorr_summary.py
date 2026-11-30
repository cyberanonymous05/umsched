"""Summary of the corrected controller at 4 GiB (Amendment 35). Reads results/raw/exp03_heldout_hw_pacorr and the existing 4 GiB cells (results/revision_policy_extras_cells.csv: unmanaged and the frozen controller).
Per seed, loads averaged; t intervals over seeds; checks D1-D3. Writes results/pacorr_summary.json."""
import glob, json, os, sys
import numpy as np, pandas as pd
from scipy import stats
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "analysis"))
from revision_policy_extras import cell  # noqa: E402
rows = []
for p in sorted(glob.glob(os.path.join(ROOT, "results", "raw", "exp03_heldout_hw_pacorr", "*", ""))):
    m = json.load(open(p + "meta.json")); r = cell(p.rstrip("/")); r.update(aborted=bool(m.get("aborted")), reason=m.get("abort_reason", "")); rows.append(r)
new = pd.DataFrame(rows); new.to_csv(os.path.join(ROOT, "results", "pacorr_cells.csv"), index=False)
old = pd.read_csv(os.path.join(ROOT, "results", "revision_policy_extras_cells.csv"))
ps = lambda d: d.groupby("seed")[["slo_offered", "slo_decode", "shed"]].agg({"slo_offered": "mean", "slo_decode": "mean", "shed": "sum"})
u, f, c = ps(old[old.policy == "unmanaged"]), ps(old[old.policy == "pressure_aware_tuned"]), ps(new[~new.aborted])
seeds = sorted(set(c.index)); out = {"cells": len(new), "aborted": new[new.aborted][["seed", "load", "reason"]].to_dict("records"), "seeds": seeds}
def ci(x):
    x = np.asarray(x); n = len(x); se = x.std(ddof=1) / np.sqrt(n); t = stats.t.ppf(.975, n - 1); return [float(x.mean()), float(x.mean() - t * se), float(x.mean() + t * se), int((x < 0).sum()), n]
if len(seeds) >= 3:
    out["corrected_vs_unmanaged"] = ci((c.slo_offered - u.slo_offered.loc[seeds]).to_numpy())
    out["frozen_vs_unmanaged"] = ci((f.slo_offered.loc[seeds] - u.slo_offered.loc[seeds]).to_numpy())
    out["corrected_vs_frozen"] = ci((c.slo_offered - f.slo_offered.loc[seeds]).to_numpy())
    out["decode_aware_corrected_vs_unmanaged"] = ci((c.slo_decode - u.slo_decode.loc[seeds]).to_numpy())
    out["levels"] = dict(unmanaged=float(u.slo_offered.loc[seeds].mean()), frozen=float(f.slo_offered.loc[seeds].mean()), corrected=float(c.slo_offered.mean()))
    out["shed_total_corrected"] = int(c.shed.sum()); out["shed_total_frozen"] = int(f.shed.loc[seeds].sum())
    out["D1"] = bool(out["corrected_vs_unmanaged"][0] > -0.140); out["D2"] = bool(out["corrected_vs_unmanaged"][0] < 0.15 and out["corrected_vs_unmanaged"][3] >= 3); out["D3"] = bool(out["shed_total_corrected"] <= 10)
json.dump(out, open(os.path.join(ROOT, "results", "pacorr_summary.json"), "w"), indent=1, default=float); print(json.dumps(out, indent=1, default=float))
