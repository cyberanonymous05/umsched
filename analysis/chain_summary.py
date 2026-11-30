"""Summary of exp16 (chain workload, Amendment 30). Usage: python analysis/chain_summary.py results/raw/exp16_chain_<ts>
Per cell: completed-chain fraction, chain SLO (all four steps complete and meet the TTFT SLO of Table X), chain end-to-end latency median and p95.
Paired over seeds against unmanaged (t intervals); checks predictions C1-C3. Writes results/exp16_chains_summary.json and results/exp16_chains_cells.csv.
"""
import json, os, sys
import numpy as np, pandas as pd
from scipy import stats
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from umsched.policies import PREFILL_TPS, SLO_TTFT_S  # noqa: E402

def cell(path):
    m = json.load(open(path + "/meta.json")); res = json.load(open(path + "/results.json"))
    by = {}
    for r in res:
        by.setdefault(m["chain_of"][str(r["rid"])], {})[r["model"]] = r
    n = m["n_chains"]; done = ok = 0; e2e = []
    for c in range(n):
        steps = by.get(c, {})
        good = len(steps) == 4 and all(not s["error"] and s["t_first"] for s in steps.values())
        if good:
            done += 1
            slo = all((s["t_first"] - s["t_arrival"]) <= max(SLO_TTFT_S[s["model"]], 3.0 * s["n_prompt"] / PREFILL_TPS[s["model"]]) for s in steps.values())
            ok += slo
            e2e.append(max(s["t_end"] for s in steps.values()) - steps["router"]["t_arrival"])
    return dict(policy=m["policy"], seed=m["seed"], chains=n, completed=done / max(1, n), chain_slo=ok / max(1, n), e2e_p50=float(np.median(e2e)) if e2e else np.nan,
                e2e_p95=float(np.percentile(e2e, 95)) if e2e else np.nan, aborted=m.get("aborted", False))

run = sys.argv[1]
rows = [cell(os.path.join(run, c)) for c in sorted(os.listdir(run)) if os.path.exists(os.path.join(run, c, "results.json"))]
d = pd.DataFrame(rows); d.to_csv(os.path.join(ROOT, "results", "exp16_chains_cells.csv"), index=False)
out = {"cells": len(d), "aborted": int(d.aborted.sum())}
base = d[d.policy == "unmanaged"].set_index("seed")
for pol, g in d.groupby("policy"):
    g = g.set_index("seed"); o = dict(levels={k: float(g[k].mean()) for k in ("completed", "chain_slo", "e2e_p50", "e2e_p95")})
    if pol != "unmanaged":
        for k in ("completed", "chain_slo", "e2e_p50", "e2e_p95"):
            x = (g[k] - base[k]).dropna().to_numpy(); n = len(x)
            se = x.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan; t = stats.t.ppf(0.975, n - 1) if n > 1 else np.nan
            o[k + "_diff"] = [float(x.mean()), float(x.mean() - t * se), float(x.mean() + t * se), int((x < 0).sum()), int(n)]
        rel = ((g.e2e_p50 - base.e2e_p50) / base.e2e_p50).dropna()
        o["C1_fewer_complete_seeds"] = int((g.completed < base.completed - 1e-9).sum()); o["C2_slo_higher_seeds"] = int((g.chain_slo > base.chain_slo + 1e-9).sum())
        o["C3_within10_seeds"] = int((rel.abs() <= 0.10).sum())
    out[pol] = o
json.dump(out, open(os.path.join(ROOT, "results", "exp16_chains_summary.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
