"""T2 / T3 of PREDICTIONS_3090.md: peak memory per (model, context, KV bits, prefill chunk) with MLX on the CUDA backend.

The measurement loop is copied from experiments/exp08_kv8_prefill.py (reset peak, stream_generate 48 tokens with EOS banned, peak above
weights = mx.get_peak_memory - active memory after load, steady KV after the request, TTFT, decode ms/token). One model resident at a
time, no ballast. Rows are appended and flushed one by one, so a crash keeps everything measured so far. A configuration that raises
(for example 8-bit KV where the backend lacks a kernel) is written as a row with its error text; after the first such error for a
(model, bits) pair the remaining runs of that pair are skipped, not retried.

usage: python -m kit_tasks.peaks_mlx --out FILE.csv [--bits 16,8] [--ctxs 1024,...] [--steps 2048,1024,512,256] [--reps 2] [--models ...]
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import os
import platform
import time
import traceback

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CORPUS = os.path.join(ROOT, "results", "data", "wikitext103_test.txt")
MODELS = {"router": "Qwen3-0.6B-4bit", "extractor": "Llama-3.2-1B-Instruct-4bit", "summarizer": "Qwen3-1.7B-4bit", "reasoner": "Qwen3-4B-4bit"}
gen = importlib.import_module("mlx_lm.generate")
FIELDS = ["model", "ctx", "bits", "step", "rep", "ok", "error", "weights_gb", "peak_gb", "peak_over_weights_gb", "steady_kv_gb", "ttft_s",
          "decode_ms", "n_gen", "n_heads", "n_kv_heads", "head_dim", "layers", "mlx", "mlx_lm", "device"]


def arch(path: str) -> dict:
    c = json.load(open(os.path.join(path, "config.json")))
    h = c["num_attention_heads"]
    return dict(n_heads=h, n_kv_heads=c.get("num_key_value_heads", h), head_dim=c.get("head_dim") or c["hidden_size"] // h,
                layers=c["num_hidden_layers"])


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--bits", default="16")
    ap.add_argument("--ctxs", default="1024,2048,4096,8192,12288,16384")
    ap.add_argument("--steps", default="2048,1024,512,256")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--models", default="router,extractor,summarizer,reasoner")
    ap.add_argument("--max-tokens", type=int, default=48)
    a = ap.parse_args()
    from importlib.metadata import version
    vers = dict(mlx=version("mlx"), mlx_lm=version("mlx-lm"), device=str(mx.default_device()))
    print(f"mlx {vers['mlx']} mlx-lm {vers['mlx_lm']} device {vers['device']} on {platform.platform()}", flush=True)
    text = open(CORPUS).read()
    new = not os.path.exists(a.out)
    f = open(a.out, "a", newline="")
    w = csv.DictWriter(f, fieldnames=FIELDS)
    if new:
        w.writeheader(); f.flush()
    for key in a.models.split(","):
        path = os.path.join(ROOT, "models", MODELS[key])
        model, tok = load(path)
        ar = arch(path)
        ids_all = tok.encode(text[:6_000_000])
        eos = list(getattr(tok, "eos_token_ids", []) or [])

        def ban(tokens, logits):
            if eos:
                logits[:, eos] = -mx.inf
            return logits

        mx.clear_cache()
        weights = mx.get_active_memory() / 2**30
        failed: dict[int, str] = {}
        for ctx in [int(x) for x in a.ctxs.split(",")]:
            for bits in [int(x) for x in a.bits.split(",")]:
                for step in [int(x) for x in a.steps.split(",")]:
                    for rep in range(a.reps):
                        row = dict(model=key, ctx=ctx, bits=bits, step=step, rep=rep, weights_gb=weights, **ar, **vers)
                        if bits in failed:
                            row.update(ok=0, error="skipped after earlier error: " + failed[bits][:200])
                            w.writerow(row); f.flush(); continue
                        ids = ids_all[rep * 40_000: rep * 40_000 + ctx]
                        cache = make_prompt_cache(model)
                        kw = dict(kv_bits=bits, kv_group_size=64, quantized_kv_start=0) if bits != 16 else {}
                        try:
                            mx.clear_cache(); mx.reset_peak_memory()
                            t0 = time.perf_counter(); tt = None; n = 0
                            for _ in gen.stream_generate(model, tok, ids, max_tokens=a.max_tokens, logits_processors=[ban], prompt_cache=cache,
                                                         prefill_step_size=step, **kw):
                                if tt is None:
                                    tt = time.perf_counter() - t0
                                n += 1
                            total = time.perf_counter() - t0
                            peak = mx.get_peak_memory() / 2**30
                            mx.eval([c.state for c in cache])
                            steady = mx.get_active_memory() / 2**30 - weights
                            row.update(ok=1, error="", peak_gb=peak, peak_over_weights_gb=peak - weights, steady_kv_gb=steady, ttft_s=tt,
                                       decode_ms=1e3 * (total - tt) / max(1, n - 1), n_gen=n)
                            print(f"{key:10s} ctx={ctx:5d} bits={bits:2d} step={step:4d} rep={rep} peak-w={peak - weights:.3f} steady={steady:.3f} ttft={tt:.2f}s", flush=True)
                        except Exception as e:  # noqa: BLE001 -- recorded, not retried
                            failed[bits] = f"{type(e).__name__}: {e}"
                            row.update(ok=0, error=failed[bits][:500])
                            print(f"{key:10s} ctx={ctx:5d} bits={bits:2d} step={step:4d} rep={rep} ERROR {failed[bits][:300]}", flush=True)
                            traceback.print_exc()
                        w.writerow(row); f.flush()
                        del cache
        del model
        mx.clear_cache()
    f.close()
    print("ALLDONE", a.out, flush=True)


if __name__ == "__main__":
    main()
