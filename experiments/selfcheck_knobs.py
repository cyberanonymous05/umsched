"""Hardware self-check: does every knob the policies rely on actually take effect, for every model? (Written after two silent-knob bugs.)

Checks (per model): (1) window cache is a RotatingKVCache that stays bounded; (2) kv_bits=8 produces a QuantizedKVCache;
(3) unloading a model frees >= 80% of its weight memory; (4) the EOS ban yields exactly max_tokens tokens;
and, end-to-end through the real worker process: (5) max_kv_size lowers peak memory for the Llama extractor on a 12K prompt.
Exit code 1 if any check fails. Writes results/selfcheck_knobs.json.
"""
from __future__ import annotations

import gc
import importlib
import json
import os
import sys

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import RotatingKVCache, make_prompt_cache

from umsched.models import STACK
from umsched.runner import CORPUS, Stack, run_trace
from umsched import sysmon
from umsched.worker import Request

gen = importlib.import_module("mlx_lm.generate")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> int:
    text = open(CORPUS).read()[:3_000_000]
    results, fails = [], 0
    for key, spec in STACK.items():
        mx.clear_cache()
        base = mx.get_active_memory()
        model, tok = load(spec.resolve())
        weights = mx.get_active_memory() - base
        ids = tok.encode(text)[:4096]
        eos = list(getattr(tok, "eos_token_ids", []) or [])

        def ban(tokens, logits):
            if eos:
                logits[:, eos] = -mx.inf
            return logits

        # (1) rotating window stays bounded
        cache = [RotatingKVCache(max_size=1024, keep=4) for _ in model.layers]
        n = sum(1 for _ in gen.stream_generate(model, tok, ids, max_tokens=32, logits_processors=[ban], prompt_cache=cache))
        k = cache[0].keys.shape[2] if cache[0].keys is not None else -1
        c1 = isinstance(cache[0], RotatingKVCache) and 0 < k <= 1024 + 256          # rotating cache may over-allocate one step
        # (2) kv_bits=8 gives a quantized cache
        cache2 = make_prompt_cache(model)
        n2 = sum(1 for _ in gen.stream_generate(model, tok, ids[:2048], max_tokens=16, logits_processors=[ban], prompt_cache=cache2,
                                                kv_bits=8, kv_group_size=64, quantized_kv_start=0))
        c2 = type(cache2[0]).__name__ == "QuantizedKVCache"
        # (4) EOS ban -> exactly max_tokens
        c4 = (n == 32 and n2 == 16)
        # (3) unload frees weights
        del cache, cache2, model
        gc.collect(); mx.clear_cache()
        freed = weights - (mx.get_active_memory() - base)          # bytes of weights actually released
        c3 = freed >= 0.8 * weights
        row = dict(model=key, window_bounded=bool(c1), window_len=int(k), kv8_quantized=bool(c2), eos_banned_exact=bool(c4),
                   unload_freed_frac=round(freed / weights, 3), unload_ok=bool(c3))
        fails += int(not (c1 and c2 and c3 and c4))
        results.append(row)
        print(row, flush=True)
    # (5) through the real worker: window lowers peak for the extractor (Llama defines make_cache)
    sampler = sysmon.Sampler(hz=2, swap_cap_bytes=3 << 30).start()
    st = Stack(["extractor"]); assert st.start()
    peaks = {}
    for tag, mk in (("full", None), ("window", 1024)):
        r = Request(rid=0, model="extractor", n_prompt=12000, n_gen=16, max_kv_size=mk)
        out = run_trace(st, [r], sampler, hard_timeout_s=300)
        peaks[tag] = out[0]["peak_gb"]
    st.stop(); sampler.stop()
    c5 = peaks["window"] < peaks["full"] - 0.1
    print("worker window check (extractor, 12K prompt): peak full %.2f GiB vs window %.2f GiB -> %s" % (peaks["full"], peaks["window"], "OK" if c5 else "FAIL"))
    fails += int(not c5)
    json.dump(dict(per_model=results, worker_window_peak_gb=peaks, worker_window_ok=bool(c5), failures=fails),
              open(os.path.join(ROOT, "results", "selfcheck_knobs.json"), "w"), indent=1)
    print("SELFCHECK", "PASS" if fails == 0 else f"FAIL ({fails})")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
