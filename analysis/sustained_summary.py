"""Summary of the 25-minute sustained chain cell (Amendment 43): five 5-minute blocks by chain arrival time, plus the thermal log.
Usage: python analysis/sustained_summary.py results/raw/exp16_sustained_<ts> results/thermal_sustained.csv. Writes results/sustained_summary.json."""
import json, os, sys
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
run, therm = sys.argv[1], sys.argv[2]
cell = os.path.join(run, sorted(c for c in os.listdir(run) if os.path.exists(os.path.join(run, c, "results.json")))[0])
m = json.load(open(cell + "/meta.json")); res = json.load(open(cell + "/results.json"))
by = {}
for r in res:
    by.setdefault(m["chain_of"][str(r["rid"])], {})[r["model"]] = r
t0 = min(r["t_arrival"] for r in res)
blocks = [dict(n=0, done=0, e2e=[]) for _ in range(5)]
for c in range(m["n_chains"]):
    steps = by.get(c)
    if not steps or "router" not in steps:
        continue
    b = min(4, int((steps["router"]["t_arrival"] - t0) // 300)); blocks[b]["n"] += 1
    if len(steps) == 4 and all(not s["error"] and s["t_first"] for s in steps.values()):
        blocks[b]["done"] += 1; blocks[b]["e2e"].append(max(s["t_end"] for s in steps.values()) - steps["router"]["t_arrival"])
# chains that never produced a router step count as not completed in their block; use planned arrivals when available
rows = []
for i, b in enumerate(blocks):
    rows.append(dict(block=i + 1, chains=b["n"], completed=b["done"] / max(1, b["n"]), e2e_median=float(np.median(b["e2e"])) if b["e2e"] else float("nan")))
# post hoc: per-request decode rate (tokens per second between the first and last token) by block and model; independent of queueing, mixes in concurrency
dec = {}
for r in res:
    if r["error"] or not r.get("t_first") or r.get("n_gen_done", 0) < 8 or not r.get("t_end"):
        continue
    b = min(4, int((r["t_arrival"] - t0) // 300)); dur = r["t_end"] - r["t_first"]
    if dur > 0: dec.setdefault(r["model"], [[] for _ in range(5)])[b].append((r["n_gen_done"] - 1) / dur)
decode_tps = {mod: [round(float(np.median(v)), 1) if v else None for v in bl] for mod, bl in dec.items()}
states = [l.strip().split(",")[1] for l in open(therm) if "," in l]
out = dict(blocks=rows, thermal_samples=len(states), thermal_nominal=sum(s == "nominal" for s in states), non_nominal=sorted(set(states) - {"nominal"}),
           aborted=m.get("aborted", False), n_chains=m["n_chains"], decode_tps_median_by_block=decode_tps)
out["TH1"] = out["thermal_nominal"] == out["thermal_samples"]
out["TH2"] = abs(rows[-1]["completed"] - rows[0]["completed"]) <= 0.10
out["TH3"] = bool(abs(rows[-1]["e2e_median"] / rows[0]["e2e_median"] - 1) <= 0.15)
json.dump(out, open(os.path.join(ROOT, "results", "sustained_summary.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
