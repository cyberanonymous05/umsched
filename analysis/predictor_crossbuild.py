"""Amendment 45 (a) and (b): the October peak-memory predictor on requests from another OS build, and Amendment 39 redone with the paper's fitting procedure. CPU only.
(a) results/footprint_model.json (trained on macOS 27.0.1) applied unchanged to every full-cache request of the November sweeps (27.2.1). P1, P2 were fixed beforehand.
(b) POST HOC: context extrapolation and leave-one-model-out with degree chosen by 5-fold CV (Amendment 39 used degree 1), and the exp08 check that had been dropped. Writes results/predictor_crossbuild.json."""
import json, os, sys
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "analysis"))
from footprint_predictor import requests, analytic, TRAIN, TEST  # noqa: E402
from umsched.policies import WEIGHTS_GIB  # noqa: E402
feats = lambda x, deg: np.vstack([np.asarray(x, float) ** k for k in range(deg + 1)]).T
P = json.load(open(os.path.join(ROOT, "results", "footprint_model.json")))

def learned(df):
    out = []
    for m, b, t in zip(df.model, df.bits, df.tokens):
        p = P.get(f"{m}|{b}") or P[f"{m}|16"]; out.append(WEIGHTS_GIB[m] + float(feats([t / 1000.0], p["deg"])[0] @ np.array(p["coef"])))
    return np.array(out)

def cvfit(x, y, rng):                                                              # the paper's procedure (footprint_predictor.py)
    best = None
    for deg in (1, 2):
        errs = []
        for f in np.array_split(rng.permutation(len(x)), 5):
            k = np.ones(len(x), bool); k[f] = False
            c = np.linalg.lstsq(feats(x[k], deg), y[k], rcond=None)[0]; errs.append(np.abs(feats(x[f], deg) @ c - y[f]))
        cv = float(np.median(np.concatenate(errs)))
        if best is None or cv < best[0] - 1e-4: best = (cv, deg)
    return best[1], np.linalg.lstsq(feats(x, best[1]), y, rcond=None)[0]

summ = lambda e: dict(n=int(len(e)), median_abs=float(np.median(np.abs(e))), p95_abs=float(np.percentile(np.abs(e), 95)), max_abs=float(np.abs(e).max()), bias=float(np.mean(e)), under_p95=float(np.percentile(-e, 95)))
SETS = {"b5all": ["exp03_heldout_hw_b5all"], "pacorr": ["exp03_heldout_hw_pacorr"], "swapballast": ["exp03_swapballast"], "chain": ["exp16_chain_*"], "chainswap": ["exp16_chainswap_*"], "sustained": ["exp16_sustained_*"], "swapbal": ["exp01_swapbal_*"]}
out = {"trained_on": "macOS 27.0.1 (October)", "tested_on": "macOS 27.2.1 (26B131)"}; fr = []
for nm, pat in SETS.items():
    d = requests(pat); d["set"] = nm; fr.append(d)
nov = pd.concat(fr, ignore_index=True); nov["el"], nov["ea"] = learned(nov) - nov.peak, analytic(nov) - nov.peak
octo = requests(TEST); octo["el"], octo["ea"] = learned(octo) - octo.peak, analytic(octo) - octo.peak
out["october_heldout"] = dict(learned=summ(octo.el), analytic=summ(octo.ea)); out["november_all"] = dict(learned=summ(nov.el), analytic=summ(nov.ea))
out["november_by_set"] = {k: dict(learned=summ(g.el), analytic=summ(g.ea)) for k, g in nov.groupby("set")}
out["november_by_model_bits"] = {f"{m}|{b}": dict(learned=summ(g.el), analytic=summ(g.ea)) for (m, b), g in nov.groupby(["model", "bits"])}
out["november_by_tokens"] = {lab: dict(learned=summ(g.el), analytic=summ(g.ea)) for lab, g in nov.groupby(pd.cut(nov.tokens, [0, 2000, 5018, 8000, 20000]).astype(str))}
a = out["november_all"]["learned"]; out["P1"] = bool(a["median_abs"] <= 0.036 and a["p95_abs"] <= 0.28); out["P2"] = bool(a["median_abs"] < out["november_all"]["analytic"]["median_abs"])
# same-prompt check: identical (model, bits, tokens) requests on both builds isolate the build from the prompt mix
key = ["model", "bits", "tokens"]; mo, mn = octo.groupby(key).peak.median(), nov[nov["set"].isin(["b5all", "pacorr", "swapballast"])].groupby(key).peak.median()
j = pd.concat([mo, mn], axis=1, keys=["oct", "nov"]).dropna(); dd = (j.nov - j.oct).to_numpy()
out["same_request_nov_minus_oct_gib"] = dict(n_keys=int(len(dd)), median=float(np.median(dd)), p5=float(np.percentile(dd, 5)), p95=float(np.percentile(dd, 95)), max_abs=float(np.abs(dd).max()))
# (b) post hoc
rng = np.random.default_rng(0); al = pd.concat([requests(TRAIN), requests(TEST)], ignore_index=True); al = al[al.bits == 16].copy(); al["an"] = analytic(al); L, A = [], []; per = {}
for m, g in al.groupby("model"):
    s, t = g[g.tokens <= 4000], g[g.tokens > 4000]; deg, c = cvfit(s.tokens.to_numpy() / 1000, (s.peak - WEIGHTS_GIB[m]).to_numpy(), rng)
    if len(t):
        e = WEIGHTS_GIB[m] + feats(t.tokens / 1000, deg) @ c - t.peak.to_numpy(); L += list(e); A += list(t.an - t.peak); per[m] = dict(deg=int(deg), **summ(e), analytic_median_abs=float(np.median(np.abs(t.an - t.peak))))
out["b_context_extrapolation"] = dict(train_max_tokens=4000, learned=summ(np.array(L)), analytic=summ(np.array(A)), per_model=per)
e8 = pd.read_csv(os.path.join(ROOT, "results", "exp08_kv8_prefill.csv")); e8 = e8[(e8.bits == 16) & (e8.step == 2048)]; rows = []
for r in e8.itertuples():
    q = pd.DataFrame([dict(model=r.model, bits=16, tokens=r.ctx + 48)]); rows.append(dict(model=r.model, ctx=int(r.ctx), rep=int(r.rep), measured_peak=float(r.peak_over_weights_gb), learned=float(learned(q)[0] - WEIGHTS_GIB[r.model]), analytic=float(analytic(q)[0] - WEIGHTS_GIB[r.model])))
out["b_exp08_default_chunk"] = rows
json.dump(out, open(os.path.join(ROOT, "results", "predictor_crossbuild.json"), "w"), indent=1)
f = lambda d: f"n={d['n']} median {d['median_abs']:.3f} p95 {d['p95_abs']:.3f} max {d['max_abs']:.2f} bias {d['bias']:+.3f}"
print("OCT held-out learned ", f(out["october_heldout"]["learned"])); print("NOV all      learned ", f(a)); print("NOV all      analytic", f(out["november_all"]["analytic"])); print("P1", out["P1"], "P2", out["P2"])
for k, v in out["november_by_set"].items(): print("  set", k, "|", f(v["learned"]), "| analytic median %.3f" % v["analytic"]["median_abs"])
for k, v in out["november_by_tokens"].items(): print("  tokens", k, "|", f(v["learned"]), "| analytic median %.3f" % v["analytic"]["median_abs"])
print("same request, Nov - Oct (GiB):", {k: round(v, 4) for k, v in out["same_request_nov_minus_oct_gib"].items()})
b = out["b_context_extrapolation"]; print("(b) extrapolation >4K: learned", f(b["learned"]), "| analytic", f(b["analytic"])); print({m: (v["deg"], v["n"], round(v["median_abs"], 3), round(v["analytic_median_abs"], 3)) for m, v in per.items()})
for r in rows: print("  exp08", r["model"], r["ctx"], "measured %.2f learned %.2f analytic %.2f" % (r["measured_peak"], r["learned"], r["analytic"]))
