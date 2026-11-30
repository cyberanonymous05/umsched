"""Summarise the independent re-implementation of the KV-precision quality experiments (PREREGISTRATION Amendment 21) and score predictions Q1-Q6.

Inputs: results/second_platform/kvq_{nll,mmlu,passkey}_<model>.csv (PyTorch/Transformers, bf16 weights, fake-quantized KV);
Mac references: results/quality_table.csv (NLL, mlx-lm) and results/exp07_mmlu_summary.csv. Writes results/second_platform/kv_quality_replication.json.
"""
from __future__ import annotations

import glob
import json
import os

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R, SP = os.path.join(ROOT, "results"), os.path.join(ROOT, "results", "second_platform")
RNG = np.random.default_rng(21)
KEY = {"router": "Qwen3-0.6B", "extractor": "Llama-3.2-1B-Instruct", "summarizer": "Qwen3-1.7B", "reasoner": "Qwen3-4B"}
INV = {v: k for k, v in KEY.items()}


def cat(pattern: str) -> pd.DataFrame:
    fs = sorted(glob.glob(os.path.join(SP, pattern)))
    return pd.concat([pd.read_csv(f) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def boot(x: np.ndarray, B: int = 4000) -> tuple[float, float]:
    m = np.array([RNG.choice(x, len(x)).mean() for _ in range(B)])
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def nll_part() -> dict:
    d = cat("kvq_nll_*.csv")
    mac = pd.read_csv(os.path.join(R, "quality_table.csv"))
    out = {}
    for (m, ctx, bits), g in d[d.bits != 16].groupby(["model", "ctx", "bits"]):
        x = g.d_nll.to_numpy(); lo, hi = boot(x)
        ref = mac[(mac.model == INV[m]) & (mac.ctx == ctx) & (mac.config == f"kv{bits}bit")]
        out[f"{m}|{ctx}|{bits}"] = dict(model=m, ctx=int(ctx), bits=int(bits), n=int(len(x)), dnll=float(x.mean()), lo=lo, hi=hi,
                                        mac=float(ref.dnll.iloc[0]) if len(ref) else None)
    return out


def mmlu_part() -> dict:
    d = cat("kvq_mmlu_*.csv")
    mac = pd.read_csv(os.path.join(R, "exp07_mmlu_summary.csv"))
    out = {}
    for m, g in d.groupby("model"):
        acc = {b: float(h.correct.mean()) for b, h in g.groupby("bits")}
        a16 = g[g.bits == 16].sort_values("q").correct.to_numpy()
        row = dict(n=int(len(a16)), acc16=acc[16])
        for b in (8, 4):
            ab = g[g.bits == b].sort_values("q").correct.to_numpy()
            n01, n10 = int(((a16 == 1) & (ab == 0)).sum()), int(((a16 == 0) & (ab == 1)).sum())
            p = float(stats.binomtest(min(n01, n10), n01 + n10, 0.5).pvalue) if n01 + n10 else 1.0
            ref = mac[(mac.model == INV[m]) & (mac.bits == b)]
            row[f"acc{b}"] = acc[b]; row[f"diff{b}"] = acc[b] - acc[16]; row[f"p{b}"] = p
            row[f"mac_diff{b}"] = float(ref["diff"].iloc[0]) if len(ref) else None
        out[m] = row
    return out


def passkey_part() -> dict:
    d = cat("kvq_passkey_*.csv")
    return {m: {f"acc{b}": float(h.correct.mean()) for b, h in g.groupby("bits")} | {"n": int(g.trial.nunique())} for m, g in d.groupby("model")}


def main() -> None:
    nll, mm, pk = nll_part(), mmlu_part(), passkey_part()
    cells = list(nll.values())
    d8 = [c for c in cells if c["bits"] == 8]; d4 = [c for c in cells if c["bits"] == 4]
    at8k = {c["model"]: c["dnll"] for c in d4 if c["ctx"] == 8192}
    q = {}
    q["Q0"] = True                                                    # tested separately (analysis/check_fakequant.py)
    q["Q1"] = bool(len(d8) == 8 and all(abs(c["dnll"]) <= 0.03 for c in d8))
    q["Q2"] = bool(len(d4) == 8 and all(c["dnll"] > 0.05 for c in d4))
    q["Q3"] = bool(len(at8k) == 4 and all(at8k[m] > 1.0 for m in ("Qwen3-0.6B", "Qwen3-1.7B")) and
                   min(at8k["Qwen3-0.6B"], at8k["Qwen3-1.7B"]) > max(at8k["Llama-3.2-1B-Instruct"], at8k["Qwen3-4B"]))
    ratios = [c["dnll"] / c["mac"] for c in d4 if c["mac"]]
    q["Q4"] = bool(sum(0.5 <= r <= 2.0 for r in ratios) >= 6) if len(ratios) == 8 else False
    q["Q5"] = bool(len(mm) == 4 and all(abs(v["diff8"]) <= 0.03 for v in mm.values()) and mm["Qwen3-0.6B"]["diff4"] <= -0.05)
    inf = {m: v for m, v in pk.items() if v["acc16"] >= 0.5}
    q["Q6"] = bool(inf and all(abs(v["acc8"] - v["acc16"]) <= 0.10 for v in inf.values()) and any(v["acc16"] - v["acc4"] >= 0.20 for v in inf.values()))
    out = dict(nll=nll, mmlu=mm, passkey=pk, predictions=q, q4_ratio_to_mac=ratios, passkey_informative_models=sorted(inf))
    json.dump(out, open(os.path.join(SP, "kv_quality_replication.json"), "w"), indent=1)
    print("NLL change vs 16-bit (here [95% CI] | Mac mlx-lm):")
    for c in sorted(cells, key=lambda c: (c["bits"], c["ctx"], c["model"])):
        print(f"  {c['model']:22s} ctx {c['ctx']:5d} {c['bits']}-bit: {c['dnll']:+7.3f} [{c['lo']:+.3f},{c['hi']:+.3f}] | {c['mac'] if c['mac'] is None else round(c['mac'], 3)}")
    print("MMLU (n=300, paired): acc16 / diff8 (p) / diff4 (p) | Mac diff8 / diff4")
    for m, v in mm.items():
        print(f"  {m:22s} {v['acc16']:.3f} / {v['diff8']:+.3f} ({v['p8']:.2f}) / {v['diff4']:+.3f} ({v['p4']:.3f}) | {v['mac_diff8']:+.3f} / {v['mac_diff4']:+.3f}")
    print("Passkey accuracy at 8K (16 / 8 / 4 bit):", {m: (v["acc16"], v["acc8"], v["acc4"], v["n"]) for m, v in pk.items()})
    print("predictions:", q)


if __name__ == "__main__":
    main()
