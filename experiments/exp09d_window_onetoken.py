"""Exp 09d -- Amendment 17b: rotating window with ONE-TOKEN prefill (single-token path only) on Llama-3.2-1B, windows 0,4,8,12,16.

If the residual penalty of the sink-fixed window (exp09b) comes from the multi-token path (mask, concatenation, trimming), it disappears here.
Writes results/exp09d_window_onetoken.csv.
"""
from __future__ import annotations

import csv
import os
import sys

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import RotatingKVCache

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from umsched.models import STACK  # noqa: E402
from umsched.runner import CORPUS  # noqa: E402

WINDOWS, CTX, WIN, SCORE, N_WINDOWS = (0, 4, 8, 12, 16), 8192, 4096, 64, 20


def nll_onetoken(model, prompt, score):
    cache = [RotatingKVCache(max_size=WIN, keep=4) for _ in model.layers]
    for i, t in enumerate(prompt):
        model(mx.array([[t]]), cache=cache)
        if i % 256 == 255:
            mx.eval([c.keys for c in cache])
    total, prev = 0.0, prompt[-1]
    for t in score:                        # identical scoring to exp09.nll (the last prompt token is fed again)
        logits = model(mx.array([[prev]]), cache=cache)[:, -1, :].astype(mx.float32)
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        total -= lp[0, t].item()
        prev = t
    return total / len(score)


def main() -> None:
    model, tok = load(STACK["extractor"].resolve())
    ids = tok.encode(open(CORPUS).read()[:6_000_000])
    stride = (len(ids) - CTX - SCORE - 1) // N_WINDOWS
    rows = []
    for w in WINDOWS:
        seg = ids[w * stride: w * stride + CTX + SCORE]
        v = nll_onetoken(model, seg[:CTX], seg[CTX:CTX + SCORE])
        rows.append(dict(model="extractor", window_idx=w, cond="window_onetoken", nll=v))
        print(f"extractor w={w:2d} window_onetoken={v:.3f}", flush=True)
    out = os.path.join(ROOT, "results", "exp09d_window_onetoken.csv")
    with open(out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    print("OUT", out)


if __name__ == "__main__":
    main()
