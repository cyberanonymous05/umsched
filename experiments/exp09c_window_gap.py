"""Exp 09c -- is the residual rotating-window penalty on Llama-3.2-1B positional? (PREREGISTRATION Amendment 17)

"gap" control: a full (non-rotating) cache over exactly the tokens a window retains (first 4 + last 4092 prompt tokens), encoded at their
ORIGINAL positions: positions 0-3, then the RoPE offset jumps so that the recent tokens sit at 4100-8191, as in a correct rotating window.
Scoring is identical to exp09 (same windows, 512-token prefill chunks, 64 teacher-forced tokens). Writes results/exp09c_window_gap.csv.
"""
from __future__ import annotations

import argparse
import csv
import os
import sys

import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import KVCache

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from umsched.models import STACK  # noqa: E402
from umsched.runner import CORPUS  # noqa: E402


class GapKVCache(KVCache):
    """KVCache whose RoPE position (`offset`) can run ahead of its storage index (`_n`) by `shift` positions."""

    def __init__(self):
        self.keys = None
        self.values = None
        self._n = 0
        self.shift = 0

    @property
    def offset(self):                      # read by the model for RoPE and by the mask helpers
        return self._n + self.shift

    @offset.setter
    def offset(self, v):
        self._n = v - self.shift

    def update_and_fetch(self, keys, values):
        prev = self._n
        if self.keys is None or (prev + keys.shape[2]) > self.keys.shape[2]:
            B, h, _, dk = keys.shape
            n = ((keys.shape[2] + self.step - 1) // self.step) * self.step
            new_k = mx.zeros((B, h, n, dk), keys.dtype)
            new_v = mx.zeros((B, h, n, values.shape[3]), values.dtype)
            if self.keys is not None:
                self.keys = mx.concatenate([self.keys[..., :prev, :], new_k], axis=2)
                self.values = mx.concatenate([self.values[..., :prev, :], new_v], axis=2)
            else:
                self.keys, self.values = new_k, new_v
        self._n += keys.shape[2]
        self.keys[..., prev:self._n, :] = keys
        self.values[..., prev:self._n, :] = values
        return self.keys[..., :self._n, :], self.values[..., :self._n, :]

    def keys_and_values(self):
        return self.keys[..., :self._n, :], self.values[..., :self._n, :]

    def size(self):
        return self._n

    def make_mask(self, N, return_array=False, window_size=None):
        if N == 1:
            return None
        return "causal"                    # storage holds only real tokens, so a plain causal mask is exact


def nll_gap(model, sinks, recent, score_ids, shift) -> float:
    cache = [GapKVCache() for _ in model.layers]
    model(mx.array(sinks)[None], cache=cache)
    for c in cache:
        c.shift = shift
    pre = mx.array(recent)[None]
    for s in range(0, pre.shape[1], 512):
        model(pre[:, s:s + 512], cache=cache)
        mx.eval([c.keys for c in cache])
    total, prev = 0.0, recent[-1]
    for t in score_ids:                    # identical scoring to exp09.nll (the last prompt token is fed again)
        logits = model(mx.array([[prev]]), cache=cache)[:, -1, :].astype(mx.float32)
        lp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
        total -= lp[0, t].item()
        prev = t
    return total / len(score_ids)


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
            sinks, recent = prompt[:4], prompt[-(a.window - 4):]
            v = nll_gap(model, sinks, recent, score, shift=a.ctx - len(recent) - len(sinks))
            rows.append(dict(model=key, window_idx=w, cond="gap", ctx=a.ctx, win=a.window, nll=v))
            print(f"{key:10s} w={w:2d} gap={v:.3f}", flush=True)
        del model
        mx.clear_cache()
    out = os.path.join(ROOT, "results", "exp09c_window_gap.csv")
    with open(out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    print("OUT", out)


if __name__ == "__main__":
    main()
