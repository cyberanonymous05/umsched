"""Exp 08 -- can a smaller prefill chunk make 8-bit KV memory-safe? (hypothesis from F24)

F24: at 8K-token prompts 8-bit KV raised PEAK memory above weights 1.3-3.3x and TTFT 1.6-2.3x vs 16-bit. Hypothesis: the non-fused quantized
attention path materialises score matrices proportional to (prefill chunk x context), so peak should fall with a smaller prefill_step_size
while 16-bit (fused attention) is insensitive. Measures, per (model, ctx, KV bits, prefill step): peak above weights, STEADY KV memory after the
request (cache held explicitly), TTFT and decode ms/token. One model resident at a time, no ballast, 2 reps.
"""
from __future__ import annotations

import csv
import importlib
import os
import time

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

from umsched.models import STACK
from umsched.runner import CORPUS

gen = importlib.import_module("mlx_lm.generate")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PLAN = {"router": [8192], "extractor": [8192], "summarizer": [8192], "reasoner": [8192, 16384]}
STEPS = [2048, 1024, 512, 256]


def main() -> None:
    text = open(CORPUS).read()
    rows = []
    for key, ctxs in PLAN.items():
        model, tok = load(STACK[key].resolve())
        ids_all = tok.encode(text[:6_000_000])
        eos = list(getattr(tok, "eos_token_ids", []) or [])

        def ban(tokens, logits):
            if eos:
                logits[:, eos] = -mx.inf
            return logits

        mx.clear_cache()
        weights = mx.get_active_memory() / 2**30
        for ctx in ctxs:
            for bits in (16, 8):
                for step in STEPS:
                    for rep in range(2):
                        ids = ids_all[rep * 40_000: rep * 40_000 + ctx]
                        cache = make_prompt_cache(model)
                        kw = dict(kv_bits=bits, kv_group_size=64, quantized_kv_start=0) if bits != 16 else {}
                        mx.clear_cache(); mx.reset_peak_memory()
                        t0 = time.perf_counter(); tt = None; n = 0
                        for r in gen.stream_generate(model, tok, ids, max_tokens=48, logits_processors=[ban], prompt_cache=cache,
                                                     prefill_step_size=step, **kw):
                            if tt is None:
                                tt = time.perf_counter() - t0
                            n += 1
                        total = time.perf_counter() - t0
                        peak = mx.get_peak_memory() / 2**30
                        mx.eval([c.state for c in cache])
                        steady = mx.get_active_memory() / 2**30 - weights          # KV (+ small buffers) retained after the request
                        rows.append(dict(model=key, ctx=ctx, bits=bits, step=step, rep=rep, peak_over_weights_gb=peak - weights,
                                         steady_kv_gb=steady, ttft_s=tt, decode_ms=1e3 * (total - tt) / max(1, n - 1)))
                        print(f"{key:10s} ctx={ctx:5d} bits={bits:2d} step={step:4d} rep={rep} peak-w={peak - weights:.2f} steady={steady:.2f} ttft={tt:.2f}s", flush=True)
                        del cache
        del model
        mx.clear_cache()
    out = os.path.join(ROOT, "results", "exp08_kv8_prefill.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("OUT", out)


if __name__ == "__main__":
    main()
