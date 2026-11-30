"""Minimal, model-free reproducer for the mlx-lm RotatingKVCache attention-sink mask problem (paper Sec. V-E; docs/mlx_lm_rotating_cache_issue.md).
Fill a RotatingKVCache(max_size=16, keep=4) completely, then ask for the mask of the next multi-token update (chunked prefill) and check
whether the `keep` sink columns are visible to the queries of that chunk. They should be (a sliding window must still see its sinks).
Runs on CPU in a second. usage: python repro_rotating_cache_sink_mask.py"""
import mlx.core as mx
mx.set_default_device(mx.cpu)
from importlib.metadata import version
from mlx_lm.models.cache import RotatingKVCache

MAX, KEEP, N = 16, 4, 4
c = RotatingKVCache(max_size=MAX, keep=KEEP)
k = mx.zeros((1, 1, MAX, 8)); c.update_and_fetch(k, k)                 # cache is now full (offset == max_size)
mask = c.make_mask(N, return_array=True)                                # mask the model builds BEFORE the next chunk's update_and_fetch
m = mask.astype(mx.bool_) if mask.dtype != mx.bool_ else mask
m = m.reshape(m.shape[-2], m.shape[-1]).tolist()
sink = [[bool(row[j]) for j in range(KEEP)] for row in m]
visible = sum(map(sum, sink)); total = N * KEEP
print(f"mlx-lm {version('mlx-lm')}, mlx {version('mlx')}: mask shape {len(m)}x{len(m[0])}")
for i, r in enumerate(sink):
    print(f"  query {i}: sink columns visible = {r}")
print(f"sink columns visible to {visible}/{total} (query, sink) pairs ->", "BUG ABSENT" if visible == total else "BUG PRESENT (sink slots hidden from prefill queries)")
