"""Summary of exp23 (Amendment 45c): refit of the peak-memory predictor over the whole context range, six models. Checks P3-P5. Writes results/exp23_summary.json.
Fit: the paper's procedure (degree 1 or 2 by 5-fold CV) on the 'fit' contexts; test on held-out contexts. Also the October coefficients on the same isolated peaks."""
import glob, json, os
import numpy as np, pandas as pd
R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
d = pd.concat([pd.read_csv(f) for f in glob.glob(f"{R}/exp23/*.csv")], ignore_index=True); d["error"] = d.error.fillna(""); bad = d[d.error != ""]; d = d[d.error == ""]
F = lambda x, g: np.vstack([np.asarray(x, float) ** i for i in range(g + 1)]).T; old = json.load(open(f"{R}/footprint_model.json")); rng = np.random.default_rng(0); out = {"errors": bad[["model", "ctx", "bits", "error"]].to_dict("records"), "fit": {}}
def cvfit(x, y):
    best = None
    for g in (1, 2):
        e = []
        for f in np.array_split(rng.permutation(len(x)), 5):
            k = np.ones(len(x), bool); k[f] = False; c = np.linalg.lstsq(F(x[k], g), y[k], rcond=None)[0]; e.append(np.abs(F(x[f], g) @ c - y[f]))
        cv = float(np.median(np.concatenate(e)))
        if best is None or cv < best[0] - 1e-4: best = (cv, g)
    return best[1], np.linalg.lstsq(F(x, best[1]), y, rcond=None)[0]
for (mod, b), g in d.groupby(["model", "bits"]):
    f, h = g[g.split == "fit"], g[g.split == "held"]; deg, c = cvfit(f.tokens.to_numpy() / 1000, f.peak_over_weights_gib.to_numpy()); e = F(h.tokens / 1000, deg) @ c - h.peak_over_weights_gib.to_numpy()
    r = dict(deg=int(deg), coef=[float(v) for v in c], n_held=len(h), median_abs=float(np.median(np.abs(e))), max_abs=float(np.abs(e).max()), max_under=float(-e.min()), peak_16k=float(g[g.ctx == g.ctx.max()].peak_over_weights_gib.max()))
    if f"{mod}|16" in old and b == 16:
        s = g[g.ctx <= 4096]; o = old[f"{mod}|16"]; eo = F(s.tokens / 1000, o["deg"]) @ np.array(o["coef"]) - s.peak_over_weights_gib.to_numpy(); r["october_coef_median_abs_upto4k"] = float(np.median(np.abs(eo)))
    out["fit"][f"{mod}|{b}"] = r
v = out["fit"]; out["P3"] = all(v[k]["median_abs"] <= .10 for k in v if k.endswith("|16")); out["P4"] = all(v[k]["median_abs"] <= .25 for k in v if k.endswith("|8")); out["P5"] = all(v[k]["october_coef_median_abs_upto4k"] <= .15 for k in v if "october_coef_median_abs_upto4k" in v[k]); out["models"] = sorted({k.split("|")[0] for k in v})
json.dump(out, open(f"{R}/exp23_summary.json", "w"), indent=1)
for k in sorted(v): print(k, {q: (round(w, 3) if isinstance(w, float) else w) for q, w in v[k].items() if q != "coef"})
print({k: out[k] for k in ("P3", "P4", "P5")}, "errors", out["errors"])
