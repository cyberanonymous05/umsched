"""Exp 06 -- what does 8-bit KV actually do to memory? Peak vs steady-state, per model, in isolation (one model, no ballast).

Records, for each (model, ctx, kv_bits): peak memory during the request, active memory right after the request (steady-state
KV + weights), and TTFT / decode speed. Tests the footprint model assumption "8-bit KV halves memory" used by the controller.
"""
from __future__ import annotations

import csv
import importlib
import os
import time

import mlx.core as mx
from mlx_lm import load

from umsched.models import STACK
from umsched.runner import CORPUS

gen = importlib.import_module("mlx_lm.generate")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    text = open(CORPUS).read()
    rows = []
    for key, spec in STACK.items():
        model, tok = load(spec.resolve())
        ids_all = tok.encode(text[:6_000_000])
        eos = list(getattr(tok, "eos_token_ids", []) or [])

        def ban(tokens, logits):
            if eos:
                logits[:, eos] = -mx.inf
            return logits

        weights = mx.get_active_memory() / 2**30
        for ctx in (2048, 8192):
            for bits in (16, 8):
                for rep in range(2):
                    ids = ids_all[rep * 40_000: rep * 40_000 + ctx]
                    kw = dict(kv_bits=bits, kv_group_size=64, quantized_kv_start=0) if bits != 16 else {}
                    mx.clear_cache(); mx.reset_peak_memory()
                    t0 = time.perf_counter(); tt = None; n = 0
                    for r in gen.stream_generate(model, tok, ids, max_tokens=64, logits_processors=[ban], **kw):
                        if tt is None:
                            tt = time.perf_counter() - t0
                        n += 1
                    total = time.perf_counter() - t0
                    peak = mx.get_peak_memory() / 2**30
                    mx.eval(mx.zeros(1))
                    rows.append(dict(model=key, ctx=ctx, bits=bits, rep=rep, weights_gb=weights, peak_gb=peak,
                                     peak_over_weights_gb=peak - weights, ttft_s=tt, decode_ms=1e3 * (total - tt) / max(1, n - 1)))
                    print(f"{key:10s} ctx={ctx:5d} bits={bits:2d} rep={rep} peak-weights={peak - weights:.2f}GB ttft={tt:.2f}s", flush=True)
        del model
        mx.clear_cache()
    out = os.path.join(ROOT, "results", "exp06_kv_memory.csv")
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)
    print("OUT", out)


if __name__ == "__main__":
    main()
