"""Summary of exp21 (Amendment 40): quantizer families, mean dNLL over 20 windows at 8K. Checks Q1-Q4; writes results/exp21_summary.json."""
import json, os
import pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
d = pd.read_csv(os.path.join(ROOT, "results", "exp21_quantizer_families.csv"))
m = d.groupby(["model", "variant"]).d_nll.agg(["mean", "median", "max", "count"]).round(3)
print(m.to_string())
mean = lambda mod, v: float(m.loc[(mod, v), "mean"])
g64 = {"router": 4.26, "extractor": 0.19, "summarizer": 3.62, "reasoner": 0.28}      # exp17 uniform 4-bit, group 64
out = {"means": {f"{a}|{b}": float(r["mean"]) for (a, b), r in m.iterrows()}, "uniform_g64_exp17": g64}
col = ("router", "summarizer")
out["Q1"] = all(mean(x, "u4g32") > 0.5 for x in col)
out["Q2"] = all(mean(x, "u4g128") >= g64[x] for x in col)
out["Q3"] = all(mean(x, "okeep") <= 0.10 for x in col)
ok = ("extractor", "reasoner")
out["Q4"] = all(mean(x, v) <= (0.20 if v == "okeep" else 0.35) for x in ok for v in ("u4g32", "u4g128", "okeep") if (x, v) in m.index)
out["Q4_detail"] = {f"{x}|{v}": mean(x, v) for x in ok for v in ("u4g32", "u4g128", "okeep") if (x, v) in m.index}
json.dump(out, open(os.path.join(ROOT, "results", "exp21_summary.json"), "w"), indent=1)
print({k: out[k] for k in ("Q1", "Q2", "Q3", "Q4")}); print(out["Q4_detail"])
