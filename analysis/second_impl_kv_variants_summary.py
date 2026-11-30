"""Score PREREGISTRATION Amendment 24 (why 4-bit KV collapses on the smaller Qwen3 models; alternative quantizers).

Inputs: results/second_platform/kvv_{nll,passkey,diag}_<model>.csv (variants k4v8, k8v4, sink16, kchan) and, for the baseline, the 4-bit numbers inside kvv_nll
(base4_d_nll, copied from Amendment 21). Writes results/second_platform/kv_variants.json.
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SP = os.path.join(ROOT, "results", "second_platform")
RNG = np.random.default_rng(24)
VARIANTS = ["k4v8", "k8v4", "sink16", "kchan"]
SMALL, OTHER = ("Qwen3-0.6B", "Qwen3-1.7B"), ("Llama-3.2-1B-Instruct", "Qwen3-4B")


def cat(pat: str) -> pd.DataFrame:
    fs = sorted(glob.glob(os.path.join(SP, pat)))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def boot(x, B=4000):
    m = np.array([RNG.choice(x, len(x)).mean() for _ in range(B)])
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def main() -> None:
    n, p, dg = cat("kvv_nll_*.csv"), cat("kvv_passkey_*.csv"), cat("kvv_diag_*.csv")
    table = {}
    for (m, ctx), g in n.groupby(["model", "ctx"]):
        base = g[g.variant == "kchan"].base4_d_nll.to_numpy()                    # one baseline value per window
        row = {"base4": dict(mean=float(base.mean()), ci=boot(base))}
        for v in VARIANTS:
            x = g[g.variant == v].d_nll.to_numpy()
            row[v] = dict(mean=float(x.mean()), ci=boot(x), n=int(len(x)))
        table[f"{m}|{ctx}"] = row
    pk = {m: {v: int(g[g.variant == v].correct.sum()) for v in VARIANTS} | {"n": int(g.trial.nunique())} for m, g in p.groupby("model")}
    d1 = {m: float(g.ratio.mean()) for m, g in dg.groupby("model")}
    q = {}
    at = lambda m, v: table[f"{m}|8192"][v]["mean"]
    q["M1"] = bool(all(at(m, "k4v8") >= 0.5 * at(m, "base4") and at(m, "k8v4") < 0.3 for m in SMALL))
    q["M2"] = bool(all(at(m, "kchan") <= 0.25 * at(m, "base4") for m in SMALL))
    q["M3"] = bool(all(at(m, "sink16") >= 0.5 * at(m, "base4") for m in SMALL))
    q["M4"] = bool(all(pk.get(m, {}).get("kchan", 0) >= 30 for m in SMALL))
    q["M5"] = bool(all(at(m, v) <= at(m, "base4") + 0.05 for m in OTHER for v in VARIANTS))
    q["D1"] = bool(len(d1) == 4 and min(d1[m] for m in SMALL) > max(d1[m] for m in OTHER))
    out = dict(nll=table, passkey=pk, key_outlier_ratio=d1, predictions=q)
    json.dump(out, open(os.path.join(SP, "kv_variants.json"), "w"), indent=1)
    print("dNLL vs 16-bit at 8K, mean [95% CI]  (baseline 4-bit | k4v8 | k8v4 | sink16 | kchan):")
    for m in SMALL + OTHER:
        r = table.get(f"{m}|8192")
        if r:
            print(f"  {m:22s} " + " | ".join(f"{r[k]['mean']:+.3f}" for k in ["base4"] + VARIANTS))
    print("passkey /40 (k4v8, k8v4, sink16, kchan):", {m: tuple(v[k] for k in VARIANTS) for m, v in pk.items()})
    print("key-channel outlier ratio (max/median per-channel max |key|):", {m: round(v, 1) for m, v in d1.items()})
    print("predictions:", q)


if __name__ == "__main__":
    main()
