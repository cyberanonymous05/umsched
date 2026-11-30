"""Wired-memory accounting for the crash simulation and the wired-gate policy (PREREGISTRATION Amendment 19).

Measured facts it encodes (paper Sec. IV): idle system wired memory is 2.27 GiB; a model wires memory only while it
EXECUTES, and the wired increase exceeds the runtime's own peak by a model-dependent factor k (exp12, default wired
limit). The three observed kernel panics were at 14.88-14.89 GiB wired.
"""
from __future__ import annotations

import os

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GIB = float(1 << 30)
BASE_WIRED_GIB = 2.27            # median system wired memory before each exp12 run, no stack resident (results/PAPER_NUMBERS.md)
FALLBACK_K = 1.285               # mean of the two measured ratios, for the extractor and summarizer (not measured in exp12)


def wired_k() -> dict:
    """Per-model ratio (wired increase during an 8K request) / (MLX peak allocation), default wired limit, from exp12."""
    k = {m: FALLBACK_K for m in ("router", "extractor", "summarizer", "reasoner")}
    path = os.path.join(ROOT, "results", "exp12_wired_accounting.csv")
    if os.path.exists(path):
        d = pd.read_csv(path)
        d = d[d.cond == "default"]
        for m, g in d.groupby("model"):
            if m in k:
                k[m] = float((g.d_wired_gen_peak_gib / g.mlx_peak_gib).mean())
        measured = [v for m, v in k.items() if m in set(d.model)]
        if measured:
            fill = sum(measured) / len(measured)
            for m in k:
                if m not in set(d.model):
                    k[m] = fill
    return k


K = wired_k()


def executing_wired_gib(model: str, weights_gib: float, act_gib: float, kv_bytes: float, scale: float = 1.0) -> float:
    """Wired memory of ONE executing request: scale * k * (weights + workspace + realised KV).
    `scale` is 1.0 unless calibrated against concurrent hardware cells (Amendment 19b)."""
    return scale * K[model] * (weights_gib + act_gib + kv_bytes / GIB)
