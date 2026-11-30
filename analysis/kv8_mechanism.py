"""Quantitative test of the 8-bit-KV peak-memory mechanism (mlx-lm source: quantized SDPA is a composite that
materialises the attention scores, while the 16-bit path uses the fused mx.fast.scaled_dot_product_attention).

Prediction: the extra peak of 8-bit over 16-bit equals the transient score tensor minus the KV saving, i.e.
    extra(chunk) ~ c * n_q_heads * chunk * ctx * bytes_per_score  -  (KV_16 - KV_8)
and in particular it scales LINEARLY in the prefill chunk with slope n_q_heads * ctx * bytes. We fit only the
bytes-per-score factor (one scalar for all models and both contexts) and report the fit quality.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from umsched.models import STACK  # noqa: E402

GIB = 2**30


def cfg(key: str) -> dict:
    local = os.path.join(STACK[key].resolve(), "config.json")
    if os.path.exists(local):
        return json.load(open(local))
    from huggingface_hub import try_to_load_from_cache
    return json.load(open(try_to_load_from_cache(STACK[key].repo, "config.json")))


def main() -> None:
    d = pd.read_csv(os.path.join(ROOT, "results", "exp08_kv8_prefill.csv"))
    g = d.groupby(["model", "ctx", "bits", "step"])[["peak_over_weights_gb", "steady_kv_gb"]].mean().reset_index()
    rows = []
    for (m, ctx), gg in g.groupby(["model", "ctx"]):
        c = cfg(m)
        nq = c["num_attention_heads"]
        p8 = gg[gg.bits == 8].set_index("step").peak_over_weights_gb
        p16 = gg[gg.bits == 16].set_index("step").peak_over_weights_gb
        kv_saving = gg[gg.bits == 16].steady_kv_gb.mean() - gg[gg.bits == 8].steady_kv_gb.mean()
        for step in sorted(p8.index):
            scores_elems = nq * step * ctx                      # one score matrix, all query heads, chunk x context
            rows.append(dict(model=m, n_q_heads=nq, ctx=ctx, step=step, extra_gb=float(p8[step] - p16[step]),
                             kv_saving_gb=float(kv_saving), scores_elems=scores_elems,
                             scores_gb_at_4B=scores_elems * 4 / GIB))
    t = pd.DataFrame(rows)
    # fit one scalar: extra + kv_saving = beta * scores_elems  (beta = effective bytes per score element)
    y = (t.extra_gb + t.kv_saving_gb).to_numpy() * GIB
    x = t.scores_elems.to_numpy().astype(float)
    beta = float((x @ y) / (x @ x))
    t["pred_extra_gb"] = (beta * x / GIB) - t.kv_saving_gb
    t["resid_gb"] = t.extra_gb - t.pred_extra_gb
    ss_res = float(((t.extra_gb - t.pred_extra_gb) ** 2).sum())
    ss_tot = float(((t.extra_gb - t.extra_gb.mean()) ** 2).sum())
    pd.set_option("display.width", 220)
    print(t.round(3).to_string(index=False))
    print(f"\nfitted bytes per score element: {beta:.2f} (fp16 = 2, fp32 = 4)")
    print(f"R^2 of predicted vs measured extra peak: {1 - ss_res / ss_tot:.3f}   median |residual| = {t.resid_gb.abs().median():.3f} GiB")
    t.to_csv(os.path.join(ROOT, "results", "kv8_mechanism.csv"), index=False)


if __name__ == "__main__":
    main()
