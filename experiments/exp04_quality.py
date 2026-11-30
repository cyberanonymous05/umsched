"""Exp 04 -- quality cost of KV-cache quantization (the price of the precision ladder).

Teacher-forced next-token NLL on held-out wikitext windows. For each window: prefill `ctx`
tokens, then score the next `score` tokens one step at a time. The KV cache is quantized after
every forward pass with the same call mlx_lm.generate_step uses, so this mirrors deployment.
Reports mean NLL and delta-perplexity vs the fp16-KV run on the SAME windows.

Usage: python -m experiments.exp04_quality --model reasoner --bits 16,8,4 --ctx 2048,8192 --windows 6
"""
from __future__ import annotations

import argparse
import csv
import importlib
import math
import os
import time

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

from umsched.models import STACK
from umsched.runner import CORPUS

gen = importlib.import_module("mlx_lm.generate")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def window_nll(model, ids, ctx: int, score: int, bits: int, max_kv: int | None = None, step: int = 2048) -> float:
    """Prefill ids[:ctx-1]; then feed ids[ctx-1+i] and score the prediction of ids[ctx+i]."""
    if max_kv:
        from mlx_lm.models.cache import RotatingKVCache
        cache = [RotatingKVCache(max_size=max_kv, keep=4) for _ in model.layers]   # make_cache models ignore max_kv_size
    else:
        cache = make_prompt_cache(model)
    kb = None if bits == 16 else bits
    pre = mx.array(ids[: ctx - 1])[None]
    for s in range(0, ctx - 1, step):                  # chunked prefill like generate_step
        model(pre[:, s:s + step], cache=cache)
        gen.maybe_quantize_kv_cache(cache, 0, 64, kb)
        mx.eval([c.state for c in cache])
    nll = 0.0
    for i in range(score):
        logits = model(mx.array([[ids[ctx - 1 + i]]]), cache=cache)[:, -1, :].astype(mx.float32)
        gen.maybe_quantize_kv_cache(cache, 0, 64, kb)
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        nll -= lp[0, ids[ctx + i]].item()
    return nll / score


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="reasoner")
    ap.add_argument("--bits", default="16,8,4")
    ap.add_argument("--ctx", default="2048")
    ap.add_argument("--score", type=int, default=64)
    ap.add_argument("--windows", type=int, default=6)
    ap.add_argument("--max-kv", type=int, default=0, help="rotating-window KV size (0 = full cache)")
    ap.add_argument("--step", type=int, default=2048, help="prefill chunk size")
    ap.add_argument("--tag", default="pilot")
    a = ap.parse_args()

    spec = STACK[a.model]
    model, tok = load(spec.resolve())
    ids = tok.encode(open(CORPUS).read()[:6_000_000])
    out = os.path.join(ROOT, "results", "raw", f"exp04_{a.tag}_{int(time.time())}.csv")
    rows = []
    for ctx in [int(c) for c in a.ctx.split(",")]:
        stride = (len(ids) - ctx - a.score - 1) // a.windows
        for w in range(a.windows):
            start = w * stride
            win = ids[start: start + ctx + a.score]
            base = None
            for bits in [int(b) for b in a.bits.split(",")]:
                nll = window_nll(model, win, ctx, a.score, bits, a.max_kv or None, a.step)
                base = nll if bits == 16 else base
                rows.append(dict(model=a.model, ctx=ctx, window=w, bits=bits, max_kv=a.max_kv, step=a.step, nll=nll,
                                 d_nll=(nll - base) if base is not None else float("nan")))
                print(f"ctx={ctx} w={w} bits={bits} nll={nll:.4f}", flush=True)
    with open(out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)
    print("OUT", out)
    for ctx in sorted({r["ctx"] for r in rows}):
        for bits in sorted({r["bits"] for r in rows}, reverse=True):
            xs = [r for r in rows if r["ctx"] == ctx and r["bits"] == bits]
            m = sum(r["nll"] for r in xs) / len(xs)
            print(f"ctx={ctx:6d} bits={bits:2d} mean_nll={m:.4f} ppl={math.exp(m):.3f}")


if __name__ == "__main__":
    main()
