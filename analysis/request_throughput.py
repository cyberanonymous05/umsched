"""Completed requests per second and per-model generation rates of the 80 held-out cells (4 GiB wired ballast, macOS 27.0.1), from existing raw data (Reviewer 5). No new runs. Writes results/request_throughput.csv, per_model_rates.csv."""
import json, os, sys
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = os.path.join(ROOT, "results")
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "analysis"))
from sensitivity_slo import cell_dirs  # noqa: E402
CAL = json.load(open(os.path.join(R, "calibration.json")))["models"]
rows, per = [], []
for p in cell_dirs():
    m = json.load(open(p + "/meta.json")); r = json.load(open(p + "/results.json")); ok = [x for x in r if not x["error"] and x["t_first"]]
    span = max(x["t_end"] for x in r) - min(x["t_arrival"] for x in r)
    rows.append(dict(policy=m["policy"], load=m["load"], seed=m["seed"], completed=len(ok), offered=m["n_requests"], rps=len(ok) / span, tokens_per_s=sum(len(x["tok_t"]) for x in ok) / span))
    if m["policy"] == "unmanaged":
        for x in ok:
            if len(x["tok_t"]) >= 2: per.append(dict(load=m["load"], model=x["model"], tok_s=(len(x["tok_t"]) - 1) / (x["t_end"] - x["t_first"]), e2e=x["t_end"] - x["t_arrival"], iso_tok_s=1e3 / np.interp(x["n_prompt"], [int(k) for k in sorted(CAL[x["model"]]["dec_ms_at_ctx"], key=int)], [CAL[x["model"]]["dec_ms_at_ctx"][k] for k in sorted(CAL[x["model"]]["dec_ms_at_ctx"], key=int)])))
d = pd.DataFrame(rows); g = d.groupby(["policy", "load"])[["rps", "tokens_per_s"]].mean().unstack().round(3); d.to_csv(f"{R}/request_throughput.csv", index=False)
q = pd.DataFrame(per); t = q.groupby("model").agg(n=("tok_s", "size"), tok_s=("tok_s", "median"), iso_tok_s=("iso_tok_s", "median"), e2e=("e2e", "median")); t["ratio"] = t.iso_tok_s / t.tok_s; t.to_csv(f"{R}/per_model_rates.csv")
print(g); print(t.round(2)); print("cells", len(d), "offered", int(d[d.policy == 'unmanaged'].offered.sum()))
