"""Summary of exp24 (Amendment 47): constant load for an hour and a 90-minute chain cell, with a valid thermal log and the power state. Checks L1-L4. Usage: python analysis/exp24_summary.py <chain run dir>. Writes results/exp24_summary.json."""
import json, os, sys
import numpy as np, pandas as pd
R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results"); d = pd.read_csv(f"{R}/exp24_constant.csv"); o = {"seconds": float(d.t_rel.max()), "iterations": int(d["iter"].max() + 1)}; T = d.t_rel.max()
def power(f):
    p = pd.read_csv(f"{R}/{f}"); return dict(samples=len(p), thermal_levels={str(k): int(v) for k, v in p.thermal_level.value_counts().items()}, ns_states={str(k): int(v) for k, v in p.ns_thermal_state.value_counts().items()}, ac_all=bool((p.source == "AC Power").all()), lowpower_all_zero=bool((p.lowpowermode == 0).all()))
o["constant_power"], o["chain_power"] = power("exp24_constant_power.csv"), power("exp24_chain_power.csv"); o["decode"] = {}
for m, g in d.groupby("model"):
    a, b = g[(g.t_rel >= 60) & (g.t_rel < 660)], g[g.t_rel >= T - 600]; by = g.groupby((g.t_rel // 600).astype(int)).decode_tps.median()
    o["decode"][m] = dict(first10=float(a.decode_tps.median()), last10=float(b.decode_tps.median()), change=float(b.decode_tps.median() / a.decode_tps.median() - 1), ttft_change=float(b.ttft_s.median() / a.ttft_s.median() - 1), by_10min=[round(float(x), 2) for x in by], cv=float(g.decode_tps.std() / g.decode_tps.mean()))
o["L1"] = o["constant_power"]["thermal_levels"].get("0", 0) / o["constant_power"]["samples"] >= .95; o["L2"] = all(abs(v["change"]) <= .05 for v in o["decode"].values()); o["L3"] = all(o[k][q] for k in ("constant_power", "chain_power") for q in ("ac_all", "lowpower_all_zero"))
run = sys.argv[1]; c = [x for x in os.listdir(run) if os.path.exists(f"{run}/{x}/results.json")][0]; m, res = json.load(open(f"{run}/{c}/meta.json")), json.load(open(f"{run}/{c}/results.json")); t0 = min(r["t_arrival"] for r in res); by = {}
for r in res: by.setdefault(m["chain_of"][str(r["rid"])], {})[r["model"]] = r
B = {}
for s in by.values():
    if "router" in s: B.setdefault(int((s["router"]["t_arrival"] - t0) // 900), []).append((len(s) == 4 and all(not x["error"] and x["t_first"] for x in s.values()), max(x["t_end"] for x in s.values()) - s["router"]["t_arrival"]))
o["chain"] = dict(n_chains=m["n_chains"], started=len(by), aborted=m.get("aborted", False), blocks=[dict(block=k + 1, chains=len(v), completed=float(np.mean([x[0] for x in v])), e2e_median=float(np.median([x[1] for x in v]))) for k, v in sorted(B.items())]); o["L4"] = all(b["completed"] == 1 for b in o["chain"]["blocks"]) and o["chain"]["started"] == m["n_chains"]
json.dump(o, open(f"{R}/exp24_summary.json", "w"), indent=1); print(json.dumps(o, indent=1))
