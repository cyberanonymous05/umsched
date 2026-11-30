"""One model per OS process. Serves requests FIFO and reports per-request timing.

Separate processes mirror a realistic deployment (independent apps/agents sharing one
unified-memory pool) and avoid MLX thread-safety questions.
"""
from __future__ import annotations

import os
import time
import traceback
from dataclasses import dataclass, field
from typing import Optional


@dataclass
class Request:
    rid: int
    model: str
    n_prompt: int
    n_gen: int
    corpus_off: int = 0
    t_arrival: float = 0.0          # time.monotonic() at logical arrival
    kv_bits: Optional[int] = None
    max_kv_size: Optional[int] = None
    prefill_step: Optional[int] = None


@dataclass
class Result:
    rid: int
    model: str
    n_prompt: int
    n_gen_done: int = 0
    t_arrival: float = 0.0
    t_start: float = 0.0
    t_first: float = 0.0
    t_end: float = 0.0
    tok_t: list = field(default_factory=list)   # monotonic timestamp of each yielded token
    prompt_tps: float = 0.0
    gen_tps: float = 0.0
    peak_gb: float = 0.0
    active_gb: float = 0.0
    cache_gb: float = 0.0
    rss_gb: float = 0.0
    kv_bits: Optional[int] = None
    max_kv_size: Optional[int] = None
    prefill_step: Optional[int] = None
    error: str = ""


def worker_main(repo: str, key: str, corpus_path: str, req_q, res_q, cache_limit_gb: float | None,
                preload: bool = True):
    import mlx.core as mx
    import numpy as np
    import psutil
    from mlx_lm import load
    from mlx_lm.generate import stream_generate  # noqa: F401  (module attr via import below)
    import importlib
    gen = importlib.import_module("mlx_lm.generate")

    proc = psutil.Process(os.getpid())
    try:
        t0 = time.monotonic()
        model, tok = (load(repo) if preload else (None, None))
        if cache_limit_gb is not None:
            mx.set_cache_limit(int(cache_limit_gb * 2**30))
        eos = list(getattr(tok, "eos_token_ids", []) or []) if tok else []
        corpus_ids_cache: dict = {}
        text = open(corpus_path).read()

        def ban_eos(tokens, logits):
            if eos:
                logits[:, eos] = -mx.inf
            return logits

        def get_ids(n: int, off: int):
            if "all" not in corpus_ids_cache:
                corpus_ids_cache["all"] = tok.encode(text[:6_000_000])
            ids = corpus_ids_cache["all"]
            off = off % max(1, len(ids) - n)
            return ids[off: off + n]

        def warm():
            for _ in gen.stream_generate(model, tok, get_ids(64, 0), max_tokens=4,
                                         logits_processors=[ban_eos]):
                pass

        if preload:      # warm-up compiles kernels so the first real request is not charged for it
            warm()
        res_q.put(("ready", key, time.monotonic() - t0, mx.get_active_memory() / 2**30))
    except Exception:
        res_q.put(("fatal", key, traceback.format_exc()))
        return

    while True:
        req = req_q.get()
        if req is None:
            break
        if isinstance(req, tuple):                       # control message
            t0 = time.monotonic()
            if req[0] == "unload" and model is not None:
                model, tok, corpus_ids_cache = None, None, {}
                import gc
                gc.collect()
                mx.clear_cache()
                res_q.put(("unloaded", key, time.monotonic() - t0, mx.get_active_memory() / 2**30))
            elif req[0] == "load" and model is None:
                try:
                    model, tok = load(repo)
                    eos = list(getattr(tok, "eos_token_ids", []) or [])
                    warm()
                    res_q.put(("loaded", key, time.monotonic() - t0, mx.get_active_memory() / 2**30))
                except Exception:
                    res_q.put(("fatal", key, traceback.format_exc()))
                    return
            continue
        r = Result(rid=req.rid, model=key, n_prompt=req.n_prompt, t_arrival=req.t_arrival,
                   kv_bits=req.kv_bits, max_kv_size=req.max_kv_size, prefill_step=req.prefill_step)
        try:
            ids = get_ids(req.n_prompt, req.corpus_off)
            kw = {}
            if req.kv_bits:
                kw.update(kv_bits=req.kv_bits, kv_group_size=64, quantized_kv_start=0)
            if req.max_kv_size:
                # explicit rotating cache: models with their own make_cache (e.g. Llama-3.2) silently ignore max_kv_size
                from mlx_lm.models.cache import RotatingKVCache
                kw["prompt_cache"] = [RotatingKVCache(max_size=req.max_kv_size, keep=4) for _ in model.layers]
            if req.prefill_step:
                kw["prefill_step_size"] = req.prefill_step
            mx.reset_peak_memory()
            r.t_start = time.monotonic()
            last = None
            for last in gen.stream_generate(model, tok, ids, max_tokens=req.n_gen,
                                            logits_processors=[ban_eos], **kw):
                now = time.monotonic()
                if not r.tok_t:
                    r.t_first = now
                    res_q.put(("first", req.rid, key, now))
                r.tok_t.append(now)
            r.t_end = time.monotonic()
            if last is not None:
                r.n_gen_done = last.generation_tokens
                r.prompt_tps, r.gen_tps = last.prompt_tps, last.generation_tps
        except Exception as e:  # includes Metal OOM -- a "failure cliff" is data
            r.t_end = time.monotonic()
            r.error = f"{type(e).__name__}: {str(e)[:300]}"
        r.peak_gb = mx.get_peak_memory() / 2**30
        r.active_gb = mx.get_active_memory() / 2**30
        r.cache_gb = mx.get_cache_memory() / 2**30
        r.rss_gb = proc.memory_info().rss / 2**30
        res_q.put(("result", r))
