"""Summary of the eight-policy sweep under 6 GiB of swappable (incompressible) ballast (Amendment 42): held-out seeds 11-15, load 1.0 (0.6 requests/s).
Reads results/raw/exp03_swapballast, results/revision_policy_extras_cells.csv (4 GiB wired) and results/b5all_cells.csv (5 GiB wired). Checks SW1-SW4. Writes results/swapballast_summary.json, swapballast_cells.csv."""
import glob, json, os, sys
import numpy as np, pandas as pd
from scipy import stats
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "analysis"))
from revision_policy_extras import cell  # noqa: E402
rows = []
for p in sorted(glob.glob(os.path.join(ROOT, "results", "raw", "exp03_swapballast", "*", ""))):
    if not os.path.exists(p + "results.json"):
        continue
    m = json.load(open(p + "meta.json")); h = pd.read_csv(p + "host.csv")
    r = cell(p.rstrip("/")); r.update(aborted=bool(m.get("aborted")), reason=m.get("abort_reason", ""), wired_max=float(h.wired.max() / 2 ** 30), swap_max=float(h.swap_used.max() / 2 ** 30))
    rows.append(r)
d = pd.DataFrame(rows); d.to_csv(os.path.join(ROOT, "results", "swapballast_cells.csv"), index=False)
four = pd.read_csv(os.path.join(ROOT, "results", "revision_policy_extras_cells.csv")); five = pd.read_csv(os.path.join(ROOT, "results", "b5all_cells.csv"))
out = {"cells": len(d), "aborted_cells": d[d.aborted][["policy", "seed", "reason"]].to_dict("records"), "wired_max_gib": float(d.wired_max.max()), "swap_max_gib": float(d.swap_max.max())}
base = d[d.policy == "unmanaged"].set_index("seed"); lv = {}
for pol, g in d.groupby("policy"):
    g = g.set_index("seed"); f4 = four[(four.policy == pol) & (four.load == 1.0)]; f5 = five[(five.policy == pol) & (five.load == 1.0) & (~five.aborted)]
    o = dict(n_seeds=len(g), slo_swap6=float(g.slo_offered.mean()), slo_wired4=float(f4.slo_offered.mean()), slo_wired5=float(f5.slo_offered.mean()), slo_served=float(g.slo_served.mean()), slo_decode=float(g.slo_decode.mean()),
             shed=int(g.shed.sum()), e2e_p95=float(g.e2e_p95.mean()), tokens_per_s=float(g.goodput_tps.mean()))
    if pol != "unmanaged":
        for k in ("slo_offered", "slo_decode"):
            x = (g[k] - base[k]).dropna().to_numpy(); n = len(x); se = x.std(ddof=1) / np.sqrt(n); t = stats.t.ppf(.975, n - 1)
            o[k + "_diff"] = [float(x.mean()), float(x.mean() - t * se), float(x.mean() + t * se), int((x < 0).sum()), int(n)]
    lv[pol] = o
out["levels"] = lv; u = lv["unmanaged"]
out["SW1"] = bool(len(out["aborted_cells"]) == 0 and out["wired_max_gib"] < 13.0)
out["SW2"] = bool(u["slo_swap6"] >= u["slo_wired4"] - 0.05)
out["SW3"] = bool(all(v["slo_offered_diff"][0] <= 0.05 for p, v in lv.items() if p != "unmanaged"))
out["SW4"] = bool(lv["load_on_demand"]["slo_offered_diff"][3] >= 4)
json.dump(out, open(os.path.join(ROOT, "results", "swapballast_summary.json"), "w"), indent=1, default=float)
pd.set_option("display.width", 200)
print(pd.DataFrame(lv).T[["n_seeds", "slo_wired4", "slo_wired5", "slo_swap6", "slo_served", "slo_decode", "shed"]].round(3).to_string())
for p, v in lv.items():
    if "slo_offered_diff" in v: print(p, [round(x, 3) for x in v["slo_offered_diff"][:3]], "lower in", v["slo_offered_diff"][3], "/", v["slo_offered_diff"][4], "| decode-aware", [round(x, 3) for x in v["slo_decode_diff"][:3]])
print({k: out[k] for k in out if k.startswith("SW")}, "wired max", round(out["wired_max_gib"], 2), "swap max", round(out["swap_max_gib"], 2)); print(out["aborted_cells"])
