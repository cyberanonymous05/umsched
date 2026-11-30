"""Exp 17 -- per-channel key quantization in MLX (PREREGISTRATION Amendment 33). One model at a time, no ballast.
Per model: 20 WikiText windows (same windows as exp04 --windows 20), ctx 8192, 64 scored tokens, variants fp16 / uniform 4-bit (mlx-lm's QuantizedKVCache, group 64) /
per-channel 4-bit keys + per-token 4-bit values (umsched/chancache.py). Then one 8K request per variant for steady cache bytes, prefill time and decode time.
Writes results/exp17_perchannel_mlx_nll.csv and results/exp17_perchannel_mlx_cost.csv.
"""
from __future__ import annotations

import csv, importlib, os, sys, time
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache
from umsched.chancache import ChannelQuantKVCache
from umsched.models import STACK
from umsched.runner import CORPUS

gen = importlib.import_module("mlx_lm.generate")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CTX, SCORE, WINDOWS, STEP = 8192, 64, 20, 2048


def make_cache(model, variant):
    if variant == "chan4":
        return [ChannelQuantKVCache(4, 4) for _ in model.layers]
    return make_prompt_cache(model)


def window_nll(model, ids, variant):
    cache = make_cache(model, variant)
    kb = 4 if variant == "uniform4" else None
    pre = mx.array(ids[: CTX - 1])[None]
    for s in range(0, CTX - 1, STEP):
        model(pre[:, s:s + STEP], cache=cache)
        gen.maybe_quantize_kv_cache(cache, 0, 64, kb)
        mx.eval([c.state for c in cache])
    nll = 0.0
    for i in range(SCORE):
        logits = model(mx.array([[ids[CTX - 1 + i]]]), cache=cache)[:, -1, :].astype(mx.float32)
        gen.maybe_quantize_kv_cache(cache, 0, 64, kb)
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        nll -= lp[0, ids[CTX + i]].item()
    return nll / SCORE


def cost(model, ids, variant):
    mx.clear_cache(); mx.reset_peak_memory()
    base = mx.get_active_memory()
    cache = make_cache(model, variant)
    kb = 4 if variant == "uniform4" else None
    pre = mx.array(ids[: CTX - 1])[None]
    t0 = time.perf_counter()
    for s in range(0, CTX - 1, STEP):
        model(pre[:, s:s + STEP], cache=cache)
        gen.maybe_quantize_kv_cache(cache, 0, 64, kb)
        mx.eval([c.state for c in cache])
    t_pre = time.perf_counter() - t0
    mx.clear_cache()
    steady = mx.get_active_memory() - base
    peak = mx.get_peak_memory() - base
    t0 = time.perf_counter()
    cache_nb = sum(getattr(c, "nbytes", 0) for c in cache)
    t0 = time.perf_counter()
    for i in range(32):
        lg = model(mx.array([[ids[CTX - 1 + i]]]), cache=cache)[:, -1, :].astype(mx.float32)
        gen.maybe_quantize_kv_cache(cache, 0, 64, kb)
        mx.eval(lg)                                           # force the work: without this the loop only builds the graph
    t_dec = (time.perf_counter() - t0) / 32
    return dict(steady_gib=steady / 2**30, cache_nbytes_gib=cache_nb / 2**30, peak_gib=peak / 2**30, prefill_s=t_pre, decode_ms=1e3 * t_dec)


def main():
    cost_only = "--cost-only" in sys.argv
    text = open(CORPUS).read()[:6_000_000]
    nll_rows, cost_rows = [], []
    for key, spec in STACK.items():
        model, tok = load(spec.resolve())
        ids = tok.encode(text)
        stride = (len(ids) - CTX - SCORE - 1) // WINDOWS
        for w in range(WINDOWS if not cost_only else 0):
            win = ids[w * stride: w * stride + CTX + SCORE]
            base = None
            for v in ("fp16", "uniform4", "chan4"):
                n = window_nll(model, win, v)
                base = n if v == "fp16" else base
                nll_rows.append(dict(model=key, window=w, variant=v, nll=n, d_nll=n - base))
            print(key, w, " ".join(f"{r['variant']}={r['d_nll']:+.3f}" for r in nll_rows[-3:]), flush=True)
        win = ids[: CTX + SCORE]
        for v in ("fp16", "uniform4", "chan4"):
            c = cost(model, win, v); c.update(model=key, variant=v); cost_rows.append(c)
            print(key, v, {k: round(x, 3) for k, x in c.items() if isinstance(x, float)}, flush=True)
        del model; mx.clear_cache()
    sfx = "_v2" if cost_only else ""
    for name, rows in (("nll", nll_rows), ("cost", cost_rows)):
        if not rows:
            continue
        with open(os.path.join(ROOT, "results", f"exp17_perchannel_mlx_{name}{sfx}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("OUT", flush=True)


if __name__ == "__main__":
    main()
