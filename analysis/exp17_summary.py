"""Summary and prediction check for exp17 (Amendment 33): per-channel key cache in MLX. Reads exp17_perchannel_mlx_nll.csv (20 windows x 3 variants x 4 models) and exp17_perchannel_mlx_cost_v2.csv
(one 8K request per variant, decode timed with forced evaluation). Writes results/exp17_summary.json."""
import json, os
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
n = pd.read_csv(os.path.join(ROOT, "results", "exp17_perchannel_mlx_nll.csv")); c = pd.read_csv(os.path.join(ROOT, "results", "exp17_perchannel_mlx_cost_v2.csv"))
M = ["router", "extractor", "summarizer", "reasoner"]; out = {}
rng = np.random.default_rng(0)
for m in M:
    g = n[n.model == m]; o = {}
    for v in ("uniform4", "chan4"):
        x = g[g.variant == v].d_nll.to_numpy(); bs = rng.choice(x, (2000, len(x))).mean(1)
        o[v] = dict(mean=float(x.mean()), lo=float(np.percentile(bs, 2.5)), hi=float(np.percentile(bs, 97.5)))
    cm = c[c.model == m].set_index("variant")
    o["cache_bytes_ratio_chan"] = float(cm.loc["chan4", "cache_nbytes_gib"] / cm.loc["fp16", "cache_nbytes_gib"])
    o["active_ratio_chan"] = float(cm.loc["chan4", "steady_gib"] / cm.loc["fp16", "steady_gib"])
    o["active_ratio_uniform4"] = float(cm.loc["uniform4", "steady_gib"] / cm.loc["fp16", "steady_gib"])
    o["prefill_ratio_chan"] = float(cm.loc["chan4", "prefill_s"] / cm.loc["fp16", "prefill_s"]); o["decode_ratio_chan"] = float(cm.loc["chan4", "decode_ms"] / cm.loc["fp16", "decode_ms"])
    o["peak_gib"] = {v: float(cm.loc[v, "peak_gib"]) for v in cm.index}; out[m] = o
out["Q1"] = bool(all(abs(out[m]["chan4"]["mean"]) <= 0.05 for m in M))
out["Q2"] = bool(out["router"]["uniform4"]["mean"] >= 3 and out["summarizer"]["uniform4"]["mean"] >= 3 and all(out[m]["uniform4"]["mean"] >= 0.15 for m in M))
out["Q3_cache_bytes"] = bool(all(out[m]["cache_bytes_ratio_chan"] <= 0.32 for m in M)); out["Q3_active_memory"] = bool(all(out[m]["active_ratio_chan"] <= 0.32 for m in M))
json.dump(out, open(os.path.join(ROOT, "results", "exp17_summary.json"), "w"), indent=1)
for m in M:
    o = out[m]; print(m, "uniform4 %+.3f | chan4 %+.3f [%+.3f,%+.3f] | cache bytes %.2fx active %.2fx (uniform4 %.2fx) | prefill x%.2f decode x%.2f | peak" % (o["uniform4"]["mean"], o["chan4"]["mean"], o["chan4"]["lo"], o["chan4"]["hi"], o["cache_bytes_ratio_chan"], o["active_ratio_chan"], o["active_ratio_uniform4"], o["prefill_ratio_chan"], o["decode_ratio_chan"]), {k: round(x, 2) for k, x in o["peak_gib"].items()})
print({k: out[k] for k in out if k.startswith("Q")})
