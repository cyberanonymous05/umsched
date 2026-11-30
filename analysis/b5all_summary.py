"""Summary of the 5 GiB policy sweep (Amendment 31): all eight policies, held-out seeds 11-15, load 1.0 (0.6 requests/s) complete; load 1.5 partial (the wired guard tripped).
Reads results/raw/exp03_heldout_hw_b5all and results/revision_policy_extras_cells.csv (the 4 GiB cells). Checks B1-B5. Writes results/b5all_summary.json, results/b5all_cells.csv.
"""
import glob, json, os, sys
import numpy as np, pandas as pd
from scipy import stats
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "analysis"))
from revision_policy_extras import cell  # noqa: E402
rows = []
for p in sorted(glob.glob(os.path.join(ROOT, "results", "raw", "exp03_heldout_hw_b5all", "*", ""))):
    m = json.load(open(p + "meta.json")); h = pd.read_csv(p + "host.csv")
    r = cell(p.rstrip("/")); r.update(aborted=bool(m.get("aborted")), reason=m.get("abort_reason", ""), wired_max=float(h.wired.max() / 2 ** 30))
    rows.append(r)
d = pd.DataFrame(rows); d.to_csv(os.path.join(ROOT, "results", "b5all_cells.csv"), index=False)
four = pd.read_csv(os.path.join(ROOT, "results", "revision_policy_extras_cells.csv"))
out = {"cells": len(d), "aborted_cells": d[d.aborted][["policy", "seed", "load", "reason"]].to_dict("records")}
L1 = d[(d.load == 1.0) & (~d.aborted)]
base = L1[L1.policy == "unmanaged"].set_index("seed")
out["load1_levels"] = {}
for pol, g in L1.groupby("policy"):
    g = g.set_index("seed"); f = four[(four.policy == pol) & (four.load == 1.0)]
    o = dict(n_seeds=len(g), slo_5gib=float(g.slo_offered.mean()), slo_4gib=float(f.slo_offered.mean()), slo_served=float(g.slo_served.mean()), slo_decode=float(g.slo_decode.mean()),
             shed=int(g.shed.sum()), wired_max=float(g.wired_max.max()), e2e_p95=float(g.e2e_p95.mean()), tokens_per_s=float(g.goodput_tps.mean()))
    if pol != "unmanaged":
        for k in ("slo_offered", "slo_decode"):
            x = (g[k] - base[k]).dropna().to_numpy(); n = len(x); se = x.std(ddof=1) / np.sqrt(n); t = stats.t.ppf(.975, n - 1)
            o[k + "_diff"] = [float(x.mean()), float(x.mean() - t * se), float(x.mean() + t * se), int((x < 0).sum()), int(n)]
    out["load1_levels"][pol] = o
u = out["load1_levels"]["unmanaged"]
out["B1_no_trip"] = len(out["aborted_cells"]) == 0
out["B2_unmanaged_within_0.05_of_4GiB"] = bool(abs(u["slo_5gib"] - u["slo_4gib"]) <= 0.05)
for k, pols in (("B3", ["pressure_aware_tuned"]), ("B4", ["edf_cap2", "load_on_demand"])):
    out[k] = bool(all(out["load1_levels"][p]["slo_offered_diff"][3] >= 4 for p in pols))
out["B5"] = bool(all(abs(out["load1_levels"][p]["slo_offered_diff"][0]) <= 0.05 for p in ("fixedkv8", "static_partition")))
L15 = d[(d.load == 1.5)]
out["load1.5_partial"] = L15[["policy", "seed", "slo_offered", "aborted", "wired_max"]].round(3).to_dict("records")
json.dump(out, open(os.path.join(ROOT, "results", "b5all_summary.json"), "w"), indent=1, default=float)
pd.set_option("display.width", 200)
print(pd.DataFrame(out["load1_levels"]).T[["slo_4gib", "slo_5gib", "slo_served", "slo_decode", "shed", "wired_max"]].round(3).to_string())
for p, v in out["load1_levels"].items():
    if "slo_offered_diff" in v: print(p, [round(x, 3) for x in v["slo_offered_diff"][:3]], "lower in", v["slo_offered_diff"][3], "/", v["slo_offered_diff"][4], "| decode-aware", [round(x, 3) for x in v["slo_decode_diff"][:3]])
print({k: out[k] for k in out if k.startswith("B")}); print(out["aborted_cells"])
