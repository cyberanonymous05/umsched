# FILED 2026-11-02 as https://github.com/ml-explore/mlx-lm/issues/2028 (the filed text is a shortened, self-contained version of this draft)

**Title:** RotatingKVCache: multi-token mask hides the `keep` (attention-sink) slots during chunked prefill

**Version:** mlx-lm 0.32.0, MLX 0.32.3, macOS 27.0.1 (Apple M5). File: `mlx_lm/models/cache.py`, `RotatingKVCache.make_mask`.

**Also checked (2026-10-29).** (1) The same mask is returned by the newest release on PyPI, mlx-lm 0.32.2 with MLX 0.32.4. The model-free reproducer `scripts/repro_rotating_cache_sink_mask.py` (CPU, one second) fills a `RotatingKVCache(max_size=16, keep=4)`,
asks for the mask of the next 4-token update, and finds that sink column `j` is visible only to queries `i >= j` (10 of 16 query/sink pairs visible; all 16 expected) on both 0.32.0 and 0.32.2. (2) The NLL effect below was replicated on a second platform
(Linux x86_64, NVIDIA RTX 3090, MLX 0.32.3 CUDA backend, mlx-lm 0.32.0): stock window within 0.020 NLL of the Apple M5 numbers on all four models, the fix removes 97% / 82% of the excess on Qwen3-0.6B / Llama-3.2-1B, and one-token prefill matches the fixed window within 0.002
(results/second_platform/window_replication.json). A web search on 2026-10-29 found no existing report of this problem.

**What happens.** For multi-token updates (`N > 1`, i.e. every prefill chunk), `make_mask` returns
`create_causal_mask(N, offset=min(max_size - 1, offset), window_size=max_size)`: a sliding window over the concatenated key array returned by
`_update_concat`. Once the cache is full, that array is `[keep sink tokens] + [most recent tokens] + [new chunk]`, but the window treats it as one
contiguous sequence, so query `i` of the chunk sees keys `r` with `r > offset + i - max_size`, i.e. the `keep` sink columns are masked out for every
query after the first few. The prompt is therefore encoded without attention sinks; single-token decoding uses no mask, so the corrupted
keys/values persist.

**Minimal fix (one line, after computing the window mask):** keep the first `keep` columns visible, e.g.
```python
if N > 1 and self.keep and isinstance(m, mx.array):
    m = mx.concatenate([mx.ones((N, self.keep), dtype=m.dtype), m[:, self.keep:]], axis=1)
```

**Effect (teacher-forced NLL over 64 tokens after an 8,192-token WikiText prompt, window 4096, keep 4, 512-token prefill chunks,
20 windows per model; excess over a full cache holding the first 4 + last 4092 tokens; 95% bootstrap intervals):**

| Model (4-bit) | as shipped | with fix |
|---|---|---|
| Qwen3-0.6B | +0.512 [+0.376, +0.652] | +0.011 [-0.005, +0.030] |
| Llama-3.2-1B-Instruct | +1.775 [+1.547, +2.011] | +0.320 [+0.206, +0.440] |
| Qwen3-1.7B | +0.147 [+0.015, +0.278] | -0.080 [-0.111, -0.048] |
| Qwen3-4B | -0.002 [-0.077, +0.072] | -0.020 [-0.042, +0.000] |

With the fix, chunked prefill matches one-token prefill to within 0.0012 NLL (Llama-3.2-1B, five windows), so no further defect appears in the
multi-token path; the remaining Llama-3.2-1B gap to the control is sliding-window attention itself (a full cache over the same tokens at their original
positions costs only +0.018). Reproduction: `experiments/exp09b_window_rootcause.py`, `exp09c_window_gap.py`, `exp09d_window_onetoken.py` in our artifact.

**Related (separate) issue:** `max_kv_size` is silently ignored for models that define their own `make_cache` (Llama-3.2) unless the cache is
built explicitly.
