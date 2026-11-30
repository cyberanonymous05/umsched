"""Check the predictions in PREDICTIONS_3090.md against the 3090 results and write OUT/summary.json and OUT/SUMMARY.md.

Runs on whatever exists: a task with no data is reported as "no data", never as passed. Thresholds are copied from PREDICTIONS_3090.md.
usage: python -m kit_tasks.summarize_3090 --out OUTDIR
"""
from __future__ import annotations

import argparse
import glob
import json
import os

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PREV = os.path.join(ROOT, "results", "prev_second_platform")
NEW = ["Qwen3-8B", "Qwen2.5-1.5B-Instruct", "Phi-4-mini-instruct", "granite-3.3-2b-instruct", "SmolLM3-3B"]
OLD = ["Qwen3-0.6B", "Llama-3.2-1B-Instruct", "Qwen3-1.7B", "Qwen3-4B"]
# Mac calibration of the frozen controller (umsched.policies WEIGHTS_GIB, ACT_GIB; results/calibration.json), copied here unchanged.
MAC_WEIGHTS = {"router": 0.3123474195599556, "extractor": 0.647497184574604, "summarizer": 0.9015369489789009, "reasoner": 2.109160430729389}
MAC_ACT = {"router": 0.5520735802128911, "extractor": 0.5921860262751579, "summarizer": 0.5271159522235394, "reasoner": 0.4915018882602453}
GIB = 2 ** 30
RNG = np.random.default_rng(54)


def ci(x) -> list[float]:
    x = np.asarray(x, float)
    if len(x) < 2:
        return [float("nan")] * 2
    m = np.array([RNG.choice(x, len(x)).mean() for _ in range(4000)])
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


def load(d: str, stem: str, model: str) -> pd.DataFrame | None:
    p = os.path.join(d, f"{stem}_{model}.csv")
    return pd.read_csv(p) if os.path.exists(p) else None


def t1(t1dir: str) -> dict:
    res, models = {}, {}
    for m in OLD + NEW:
        d = PREV if m in OLD else t1dir
        nll, var, diag = load(d, "kvq_nll", m), load(d, "kvv_nll", m), load(d, "kvv_diag", m)
        mmlu, pk = load(d, "kvq_mmlu", m), load(d, "kvq_passkey", m)
        if nll is None:
            continue
        e = {"group": "earlier (Amend. 21/24)" if m in OLD else "new"}
        for (ctx, bits), g in nll[nll.bits != 16].groupby(["ctx", "bits"]):
            e[f"d{bits}_{ctx}"] = float(g.d_nll.mean()); e[f"d{bits}_{ctx}_ci"] = ci(g.d_nll); e[f"n_{ctx}"] = int(len(g))
        if var is not None:
            for (ctx, v), g in var.groupby(["ctx", "variant"]):
                e[f"{v}_{ctx}"] = float(g.d_nll.mean())
        if diag is not None:
            e["ratio"] = float(diag.ratio.mean())
        if mmlu is not None:
            acc = mmlu.groupby("bits").correct.mean()
            e.update({f"mmlu{b}": float(acc[b]) for b in acc.index}); e["mmlu_n"] = int(mmlu.q.nunique())
        if pk is not None:
            acc = pk.groupby("bits").correct.mean()
            e.update({f"passkey{b}": float(acc[b]) for b in acc.index})
        models[m] = e
    res["models"] = models
    new = {m: e for m, e in models.items() if e["group"] == "new"}
    P = {}

    def verdict(conds: list[bool | None]) -> str:
        c = [x for x in conds if x is not None]
        if not c:
            return "no data"
        return ("PASS" if all(c) else "FAIL") + ("" if len(c) == len(conds) else f" (only {len(c)} of {len(conds)} checks had data)")

    g = lambda e, k: e.get(k)  # noqa: E731
    G1 = []
    for m, e in new.items():
        for ctx in (2048, 8192):
            v = g(e, f"d8_{ctx}"); G1.append(None if v is None else abs(v) <= 0.05)
        G1.append(None if "mmlu8" not in e else e["mmlu8"] - e["mmlu16"] >= -0.02)
        G1.append(None if "passkey8" not in e else e["passkey8"] >= e["passkey16"] - 0.05)
    P["G1"] = verdict(G1 if new else [None])
    have = {m: e for m, e in models.items() if "ratio" in e and "d4_2048" in e and "d4_8192" in e}
    if len(have) >= 7:
        r = [e["ratio"] for e in have.values()]
        rho2, rho8 = spearmanr(r, [e["d4_2048"] for e in have.values()])[0], spearmanr(r, [e["d4_8192"] for e in have.values()])[0]
        lo = [e["d4_2048"] < 0.3 for e in have.values() if e["ratio"] < 5]
        hi = [e["d4_2048"] > 1.0 for e in have.values() if e["ratio"] > 10]
        res["G2"] = dict(n_models=len(have), spearman_2k=float(rho2), spearman_8k=float(rho8), low_ratio_ok=lo, high_ratio_ok=hi)
        P["G2"] = verdict([rho2 >= 0.6, rho8 >= 0.6, all(lo), all(hi)])
    else:
        P["G2"] = f"no data (only {len(have)} models with ratio and NLL; need 7)"
    G3, G5 = [], []
    for m, e in new.items():
        for ctx in (2048, 8192):
            b = e.get(f"d4_{ctx}")
            if b is None or b <= 0.3:
                continue
            for k, test in (("k8v4", lambda x: x <= 0.2 * b), ("k4v8", lambda x: x >= 0.7 * b)):
                G3.append(None if f"{k}_{ctx}" not in e else bool(test(e[f"{k}_{ctx}"])))
            G5.append(None if f"sink16_{ctx}" not in e else bool(e[f"sink16_{ctx}"] >= 0.8 * b))
    P["G3"] = verdict(G3) if G3 else "not applicable (no new model with base4 dNLL > 0.3)" if new else "no data"
    P["G5"] = verdict(G5) if G5 else "not applicable (no new model with base4 dNLL > 0.3)" if new else "no data"
    P["G4"] = verdict([None if f"kchan_{c}" not in e else e[f"kchan_{c}"] <= 0.15 for e in new.values() for c in (2048, 8192)] if new else [None])
    q8 = models.get("Qwen3-8B", {})
    P["G6"] = verdict([None if "ratio" not in q8 else q8["ratio"] < 7.4] + [None if f"d4_{c}" not in q8 else q8[f"d4_{c}"] < 0.5 for c in (2048, 8192)])
    res["predictions"] = P
    return res


def peaks(path: str) -> pd.DataFrame | None:
    if not os.path.exists(path):
        return None
    d = pd.read_csv(path)
    return d


def t2(path: str) -> dict:
    d = peaks(path)
    if d is None:
        return {"predictions": {k: "no data" for k in ("C1", "C2", "C3", "C4")}}
    res = {"rows": int(len(d)), "ok": int(d.ok.sum()), "errors": sorted(set(d[d.ok == 0].error.dropna().astype(str).str[:200]))[:5],
           "versions": d[["mlx", "mlx_lm", "device"]].drop_duplicates().to_dict("records")}
    d = d[(d.ok == 1) & (d.bits == 16)].copy()
    P = {}
    m8 = d[d.ctx == 8192].groupby(["model", "step"]).peak_over_weights_gb.mean().unstack()
    res["peak_over_weights_8k"] = m8.round(4).to_dict("index")
    c1 = [bool(m8.loc[m, 2048] - m8.loc[m, 256] >= 0.2) for m in m8.index if 2048 in m8 and 256 in m8]
    P["C1"] = ("PASS" if all(c1) and len(c1) == 4 else "FAIL" if c1 else "no data") + ("" if len(c1) in (0, 4) else f" (only {len(c1)} models)")
    mean = d.groupby(["model", "ctx", "step"]).agg(pw=("peak_over_weights_gb", "mean"), h=("n_heads", "first")).reset_index()
    base = mean[mean.step == 256].set_index(["model", "ctx"]).pw
    x, y = [], []
    for r in mean[(mean.step > 256) & (mean.ctx >= 4096)].itertuples():
        if (r.model, r.ctx) in base.index:
            x.append(r.h * (r.step - 256) * r.ctx / GIB); y.append(r.pw - base[(r.model, r.ctx)])
    if len(x) >= 6:
        x, y = np.array(x), np.array(y)
        beta = float(x @ y / (x @ x)); r2 = float(1 - ((y - beta * x) ** 2).sum() / ((y - y.mean()) ** 2).sum())
        res["C2"] = dict(beta_bytes_per_score=beta, r2=r2, n=int(len(x)))
        # descriptive only (not a prediction): add a context-independent chunk term alpha x (chunk - 256)
        ch = np.array([r.step - 256 for r in mean[(mean.step > 256) & (mean.ctx >= 4096)].itertuples() if (r.model, r.ctx) in base.index], float)
        A = np.c_[ch / GIB, x]; coef = np.linalg.lstsq(A, y, rcond=None)[0]
        res["C2_descriptive_two_term"] = dict(alpha_bytes_per_chunk_token=float(coef[0]), beta=float(coef[1]),
                                              r2=float(1 - ((y - A @ coef) ** 2).sum() / ((y - y.mean()) ** 2).sum()))
        P["C2"] = "PASS" if r2 >= 0.9 else "FAIL"
    else:
        P["C2"] = "no data"
    c3, c4_pred, c4_mac, slopes = [], [], [], {}
    for m, g in d[d.step == 2048].groupby("model"):
        a = g.iloc[0]
        kvb = 2 * a.layers * a.n_kv_heads * a.head_dim * 2
        gg = g[g.ctx >= 2048]
        tokens = gg.ctx + gg.n_gen
        if gg.ctx.nunique() >= 3:
            slope = float(np.polyfit(tokens, gg.peak_gb * GIB, 1)[0])
            slopes[m] = dict(slope_bytes_per_token=slope, kv_bytes_per_token=float(kvb), ratio=slope / kvb)
            c3.append(slope >= 1.25 * kvb)
        tr, te = gg[gg.ctx.isin([2048, 8192, 16384])], gg[gg.ctx.isin([4096, 12288])]
        if tr.ctx.nunique() == 3 and len(te):
            coef = np.polyfit(tr.ctx + tr.n_gen, tr.peak_gb, 1)
            c4_pred += list(np.abs(np.polyval(coef, te.ctx + te.n_gen) - te.peak_gb))
            mac = MAC_WEIGHTS[m] + MAC_ACT[m] + (te.ctx + te.n_gen) * kvb / GIB
            c4_mac += list(np.abs(mac - te.peak_gb))
    res["C3_slopes"] = slopes
    P["C3"] = ("PASS" if all(c3) else "FAIL") + ("" if len(c3) == 4 else f" (only {len(c3)} models)") if c3 else "no data"
    if c4_pred:
        res["C4"] = dict(refit_median_abs_gib=float(np.median(c4_pred)), mac_analytic_median_abs_gib=float(np.median(c4_mac)), n=len(c4_pred))
        P["C4"] = "PASS" if np.median(c4_pred) <= 0.10 and np.median(c4_mac) >= 0.30 else "FAIL"
    else:
        P["C4"] = "no data"
    res["predictions"] = P
    return res


def t3(path: str) -> dict:
    d = peaks(path)
    if d is None:
        return {"status": "no data"}
    out = {"versions": d[["mlx", "mlx_lm", "device"]].drop_duplicates().to_dict("records"),
           "ok_by_bits": d.groupby("bits").ok.agg(["sum", "count"]).to_dict("index"),
           "first_error_by_bits": {int(b): str(g[g.ok == 0].error.iloc[0])[:300] for b, g in d.groupby("bits") if (g.ok == 0).any()}}
    ok = d[d.ok == 1]
    if len(ok):
        t = ok.groupby(["model", "ctx", "bits", "step"]).peak_over_weights_gb.mean().round(4).reset_index()
        out["peak_over_weights"] = t.to_dict("records")
    return out


def t4(path: str) -> dict:
    if not os.path.exists(path):
        return {"status": "no data"}
    d = pd.read_csv(path).pivot_table(index=["model", "window_idx"], columns="cond", values="nll").reset_index()
    prev = json.load(open(os.path.join(PREV, "window_replication.json")))["models"]
    out = {}
    for m, g in d.groupby("model"):
        ex = (g.window - g["sink"]).to_numpy()
        p = prev.get(m, {})
        out[m] = dict(n=int(len(g)), stock_excess=float(ex.mean()), ci=ci(ex), full=float(g.full.mean()),
                      pinned_cuda_stock_excess=p.get("here", {}).get("stock_excess"), pinned_mac_stock_excess=p.get("mac", {}).get("stock_excess"))
    return out


def md(s: dict) -> str:
    L = ["# 3090 results summary (auto-generated; the authors check every number again on the Mac)", ""]
    L += ["## Predictions", ""] + [f"- {k}: {v}" for k, v in {**s["T1"]["predictions"], **s["T2"]["predictions"]}.items()] + [""]
    L += ["## T1 KV precision, per model (dNLL vs 16-bit; ratio = key-channel max/median)", "",
          "| model | group | ratio | 8b 2K | 8b 8K | 4b 2K | 4b 8K | k8v4 2K | k4v8 2K | sink16 2K | kchan 2K | kchan 8K | MMLU 16/8/4 | passkey 16/8/4 |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    f = lambda e, k: "" if k not in e else f"{e[k]:+.3f}"  # noqa: E731
    for m, e in s["T1"]["models"].items():
        acc = lambda p: "/".join(f"{e[p + b]:.2f}" if p + b in e else "-" for b in ("16", "8", "4"))  # noqa: E731
        L.append(f"| {m} | {e['group']} | {e.get('ratio', float('nan')):.1f} | {f(e, 'd8_2048')} | {f(e, 'd8_8192')} | {f(e, 'd4_2048')} | {f(e, 'd4_8192')} | "
                 f"{f(e, 'k8v4_2048')} | {f(e, 'k4v8_2048')} | {f(e, 'sink16_2048')} | {f(e, 'kchan_2048')} | {f(e, 'kchan_8192')} | {acc('mmlu')} | {acc('passkey')} |")
    L += ["", "## T2 / T3 / T4 (see summary.json for all numbers)", "", "```", json.dumps({k: s[k] for k in ("T2", "T3", "T4")}, indent=1, default=str)[:12000], "```"]
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    s = {"T1": t1(os.path.join(a.out, "t1")), "T2": t2(os.path.join(a.out, "t2_peaks_pinned.csv")),
         "T3": t3(os.path.join(a.out, "t3_peaks_latest.csv")), "T4": t4(os.path.join(a.out, "t4_window_latest.csv"))}
    json.dump(s, open(os.path.join(a.out, "summary.json"), "w"), indent=1, default=str)
    open(os.path.join(a.out, "SUMMARY.md"), "w").write(md(s))
    print(md(s))


if __name__ == "__main__":
    main()
