"""Exp 09b -- root cause of the rotating-window artifact (PREREGISTRATION Amendment 16).

mlx-lm 0.32.0's RotatingKVCache.make_mask builds, for multi-token updates, a sliding-window mask over the concatenated key array.
Once the cache is full, the first `keep` entries of that array are the attention-sink tokens, and the window hides them from almost
every query of a prefill chunk. Hypothesis: the prompt is therefore encoded without attention sinks, which is what costs the NLL.
Test: same design and windows as exp09 (8K context, window 4096, keep 4, 512-token prefill chunks), conditions
  window       : stock RotatingKVCache (reproduces exp09)
  window_fixed : identical cache, except that the `keep` sink columns stay visible in every multi-token mask
Writes results/exp09b_window_rootcause.csv (per window) for comparison with results/exp09_window_anomaly.csv.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import RotatingKVCache

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "experiments"))
from exp09_window_anomaly import nll  # noqa: E402  (identical scoring procedure)
from umsched.models import STACK  # noqa: E402
from umsched.runner import CORPUS  # noqa: E402


class SinkSafeRotatingKVCache(RotatingKVCache):
    """RotatingKVCache whose multi-token mask always exposes the `keep` attention-sink slots (the only change)."""

    def make_mask(self, N, window_size=None, return_array=False):
        m = super().make_mask(N, window_size=window_size, return_array=return_array)
        if N > 1 and self.keep and isinstance(m, mx.array):
            m = mx.concatenate([mx.ones((N, self.keep), dtype=m.dtype), m[:, self.keep:]], axis=1)
        return m


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="router,extractor,summarizer,reasoner")
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--window", type=int, default=4096)
    ap.add_argument("--score", type=int, default=64)
    ap.add_argument("--windows", type=int, default=20)
    a = ap.parse_args()
    text = open(CORPUS).read()
    rows = []
    for key in a.models.split(","):
        model, tok = load(STACK[key].resolve())
        ids = tok.encode(text[:6_000_000])
        stride = (len(ids) - a.ctx - a.score - 1) // a.windows      # identical windows to exp09
        for w in range(a.windows):
            seg = ids[w * stride: w * stride + a.ctx + a.score]
            prompt, score = seg[:a.ctx], seg[a.ctx:a.ctx + a.score]
            r = {}
            for name, cls in (("window", RotatingKVCache), ("window_fixed", SinkSafeRotatingKVCache)):
                r[name] = nll(model, prompt, score, [cls(max_size=a.window, keep=4) for _ in model.layers])
                rows.append(dict(model=key, window_idx=w, cond=name, ctx=a.ctx, win=a.window, nll=r[name]))
            print(f"{key:10s} w={w:2d} window={r['window']:.3f} window_fixed={r['window_fixed']:.3f}", flush=True)
        del model
        mx.clear_cache()
    out = os.path.join(ROOT, "results", "exp09b_window_rootcause.csv")
    with open(out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    print("OUT", out)


if __name__ == "__main__":
    main()
