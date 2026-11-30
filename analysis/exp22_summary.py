"""Summary of exp22 (Amendment 46): learned-codebook and rotation-based KV quantizers. Checks R1-R5. Writes results/exp22_summary.json."""
import json, os
import pandas as pd
R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
d, p = pd.read_csv(f"{R}/exp22_nll.csv"), pd.read_csv(f"{R}/exp22_passkey.csv"); M = ["router", "extractor", "summarizer", "reasoner"]
m = d.groupby(["model", "variant"]).d_nll.agg(["mean", "median", "max", "count"]); pk = p.groupby(["model", "variant"]).correct.agg(["sum", "count"])
a = lambda x, v: float(m.loc[(x, v), "mean"]); k = lambda x, v: int(pk.loc[(x, v), "sum"])
o = dict(mean={x: {v: round(a(x, v), 4) for v in d.variant.unique()} for x in M}, max={x: {v: round(float(m.loc[(x, v), "max"]), 3) for v in d.variant.unique()} for x in M}, passkey={x: {v: k(x, v) for v in p.variant.unique()} for x in M}, windows=int(m["count"].min()), prompts=int(pk["count"].min()))
o["R1"] = all(a(x, "ctrl_u4g64") > 1 for x in ("router", "summarizer")) and all(a(x, "ctrl_u4g64") < .5 for x in ("extractor", "reasoner"))
o["R2"] = all(a(x, "had4") <= .5 for x in ("router", "summarizer")) and all(a(x, "had4") <= .15 for x in ("extractor", "reasoner"))
o["R3"] = all(a(x, "kvq_nl") <= .10 for x in M); o["R4"] = sum(a(x, "kvq_nl") <= a(x, "kvq_u") for x in M) >= 3; o["R4_count"] = sum(a(x, "kvq_nl") <= a(x, "kvq_u") for x in M)
o["R5"] = all(k(x, v) >= 18 for x in M for v in ("had4", "kvq_nl"))
json.dump(o, open(f"{R}/exp22_summary.json", "w"), indent=1); print(pd.DataFrame(o["mean"]).T.round(3).to_string()); print(pd.DataFrame(o["passkey"]).T.to_string()); print({q: o[q] for q in ("R1", "R2", "R3", "R4", "R4_count", "R5")})
