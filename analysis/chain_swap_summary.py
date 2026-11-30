"""Summary of the chain workload under swappable ballast (Amendment 41). Usage: python analysis/chain_swap_summary.py <swap run dir> <no-ballast run dir>.
Same per-cell metrics as chain_summary.py; paired over seeds against unmanaged, and unmanaged against its own no-ballast cells. Writes results/exp16_chainswap_summary.json and _cells.csv."""
import json, os, sys
import numpy as np, pandas as pd
from scipy import stats
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from umsched.policies import PREFILL_TPS, SLO_TTFT_S  # noqa: E402

def cell(path):
    m = json.load(open(path + "/meta.json")); res = json.load(open(path + "/results.json")); by = {}
    for r in res:
        by.setdefault(m["chain_of"][str(r["rid"])], {})[r["model"]] = r
    n = m["n_chains"]; done = ok = 0; e2e = []
    for c in range(n):
        steps = by.get(c, {})
        if len(steps) == 4 and all(not s["error"] and s["t_first"] for s in steps.values()):
            done += 1
            ok += all((s["t_first"] - s["t_arrival"]) <= max(SLO_TTFT_S[s["model"]], 3.0 * s["n_prompt"] / PREFILL_TPS[s["model"]]) for s in steps.values())
            e2e.append(max(s["t_end"] for s in steps.values()) - steps["router"]["t_arrival"])
    return dict(policy=m["policy"], seed=m["seed"], chains=n, completed=done / max(1, n), chain_slo=ok / max(1, n), e2e_p50=float(np.median(e2e)) if e2e else np.nan,
                e2e_p95=float(np.percentile(e2e, 95)) if e2e else np.nan, aborted=m.get("aborted", False), ballast=m.get("ballast_gib", 0.0))

def load(run):
    return pd.DataFrame([cell(os.path.join(run, c)) for c in sorted(os.listdir(run)) if os.path.exists(os.path.join(run, c, "results.json"))])

def ci(x):
    x = np.asarray(x, float); n = len(x); se = x.std(ddof=1) / np.sqrt(n); t = stats.t.ppf(0.975, n - 1)
    return [float(x.mean()), float(x.mean() - t * se), float(x.mean() + t * se), int((x < 0).sum()), n]

sw, nb = load(sys.argv[1]), load(sys.argv[2]); sw.to_csv(os.path.join(ROOT, "results", "exp16_chainswap_cells.csv"), index=False)
out = {"cells": len(sw), "aborted": int(sw.aborted.sum()), "ballast_gib": float(sw.ballast.max())}
b = sw[sw.policy == "unmanaged"].set_index("seed"); z = nb[nb.policy == "unmanaged"].set_index("seed")
for pol, g in sw.groupby("policy"):
    g = g.set_index("seed"); o = dict(levels={k: float(g[k].mean()) for k in ("completed", "chain_slo", "e2e_p50", "e2e_p95")})
    if pol != "unmanaged":
        for k in ("completed", "chain_slo", "e2e_p50", "e2e_p95"):
            o[k + "_diff_vs_unmanaged"] = ci((g[k] - b[k]).dropna())
    out[pol] = o
for k in ("completed", "chain_slo", "e2e_p50", "e2e_p95"):
    out["unmanaged_ballast_minus_noballast_" + k] = ci((b[k] - z[k]).dropna())
out["noballast_unmanaged_levels"] = {k: float(z[k].mean()) for k in ("completed", "chain_slo", "e2e_p50", "e2e_p95")}
d = lambda pol: out[pol]["chain_slo_diff_vs_unmanaged"][0]
out["CB1"] = bool(abs(out["unmanaged_ballast_minus_noballast_chain_slo"][0]) <= 0.05)
out["CB2"] = bool(abs(d("pressure_aware_tuned")) <= 0.05)
out["CB3"] = bool(abs(d("edf_cap2")) <= 0.10)
out["CB4"] = out["aborted"] == 0
json.dump(out, open(os.path.join(ROOT, "results", "exp16_chainswap_summary.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
