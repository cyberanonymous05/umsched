"""Exp 09 -- is the rotating-window NLL penalty information loss, or an implementation artifact?

F23: with a working RotatingKVCache (keep=4), Llama-3.2-1B lost +1.74 NLL at window 2048 AND +1.76 at window 4096 --
nearly independent of window size, which information loss cannot explain. Decisive test, per model at ctx 8192:
  (a) full   : full cache over all 8192 prompt tokens                      -> reference
  (b) window : RotatingKVCache(max_size=W, keep=4) over all 8192 tokens    -> what the baseline actually does
  (c) trunc  : full cache over only the LAST W prompt tokens               -> information a window retains, correctly encoded
  (d) sink   : full cache over (first 4) + (last W-4) tokens               -> StreamingLLM's intent, correctly encoded
If (b) is much worse than (c) and (d), the penalty is an implementation artifact (positions/rotation), not lost information.
"""
from __future__ import annotations

import argparse
import csv
import importlib
import os

import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.models.cache import RotatingKVCache, make_prompt_cache

from umsched.models import STACK
from umsched.runner import CORPUS

gen = importlib.import_module("mlx_lm.generate")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def nll(model, prompt_ids, score_ids, cache) -> float:
    """Prefill prompt_ids, then teacher-force score_ids one step at a time."""
    pre = mx.array(prompt_ids)[None]
    for s in range(0, pre.shape[1], 512):
        model(pre[:, s:s + 512], cache=cache)
        mx.eval([c.state for c in cache])
    total, prev = 0.0, prompt_ids[-1]
    for t in score_ids:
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
        stride = (len(ids) - a.ctx - a.score - 1) // a.windows
        for w in range(a.windows):
            seg = ids[w * stride: w * stride + a.ctx + a.score]
            prompt, score = seg[:a.ctx], seg[a.ctx:a.ctx + a.score]
            conds = {
                "full":   (prompt,                                   lambda: make_prompt_cache(model)),
                "window": (prompt,                                   lambda: [RotatingKVCache(max_size=a.window, keep=4) for _ in model.layers]),
                "trunc":  (prompt[-a.window:],                       lambda: make_prompt_cache(model)),
                "sink":   (prompt[:4] + prompt[-(a.window - 4):],    lambda: make_prompt_cache(model)),
            }
            for name, (p_ids, mk) in conds.items():
                v = nll(model, p_ids, score, mk())
                rows.append(dict(model=key, window_idx=w, cond=name, ctx=a.ctx, win=a.window, nll=v))
            r = {x["cond"]: x["nll"] for x in rows[-4:]}
            print(f"{key:10s} w={w:2d} full={r['full']:.3f} window={r['window']:.3f} trunc={r['trunc']:.3f} sink={r['sink']:.3f}", flush=True)
        del model
        mx.clear_cache()
    out = os.path.join(ROOT, "results", "exp09_window_anomaly.csv")
    with open(out, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(rows[0])); wr.writeheader(); wr.writerows(rows)
    print("OUT", out)


if __name__ == "__main__":
    main()
