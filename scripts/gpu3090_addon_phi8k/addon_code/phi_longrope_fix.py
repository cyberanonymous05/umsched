"""Amendment 54, addendum A: rerun the unchanged T1 scripts with one fix for LongRoPE models (Phi-4-mini-instruct).

Problem found in the first 3090 Ti run: transformers 5.21 chooses the short or the long LongRoPE factors per forward call,
from max(position_ids) + 1 > original_max_position_embeddings (4096). The T1 scripts prefill in 2048-token chunks, so in an
8K window the first 4096 cached keys were rotated with the short factors and the rest with the long factors. Phi-4-mini's
16-bit NLL at 8K was 9.93 (2.17 at 2K) and passkey retrieval 0/40 at every precision.

Fix: while the T1 scripts evaluate a window (NLL) or a prompt (passkey) whose context exceeds original_max_position_embeddings,
the model uses the long factors for every position, which is what one forward pass over the whole window does. Below that
length nothing changes. Models without LongRoPE are never touched. The experiment scripts themselves are not modified:
this module wraps their functions (window_nll, run_passkey) and sends the output to a new folder.

usage (from <kit>/code, PYTHONPATH=<kit>/code:<addon>/addon_code, ADDON_RESULTS=<dir>):
  python -m phi_longrope_fix quality  --models Phi-4-mini-instruct --tasks nll,passkey
  python -m phi_longrope_fix variants --models Phi-4-mini-instruct --tasks nll,passkey
"""
from __future__ import annotations

import functools
import json
import os
import sys

from transformers.modeling_rope_utils import ROPE_INIT_FUNCTIONS

import experiments.second_impl_kv_quality as q
import experiments.second_impl_kv_variants as v

STATS = {"long_applied": 0, "short_unchanged": 0, "not_longrope": 0}


class long_rope:
    """Inside this block, a LongRoPE model whose context exceeds original_max_position_embeddings uses the long factors
    for every forward call (torch.where in transformers' longrope_frequency_update then picks long in both branches)."""

    def __init__(self, model, ctx: int):
        self.model, self.ctx, self.saved = model, ctx, None

    def __enter__(self):
        cfg = self.model.config
        rp = getattr(cfg, "rope_parameters", None) or {}
        if rp.get("rope_type") != "longrope":
            STATS["not_longrope"] += 1
            return self
        omax = int(rp["original_max_position_embeddings"])
        if self.ctx <= omax:
            STATS["short_unchanged"] += 1
            return self
        rot = self.model.model.rotary_emb
        dev = rot.inv_freq.device
        long_f, _ = ROPE_INIT_FUNCTIONS["longrope"](cfg, dev, seq_len=omax + 1)
        self.saved = rot.original_inv_freq
        rot.original_inv_freq = long_f.to(dev)
        STATS["long_applied"] += 1
        return self

    def __exit__(self, *exc):
        if self.saved is not None:
            self.model.model.rotary_emb.original_inv_freq = self.saved
        return False


def _wrap_window(fn):
    @functools.wraps(fn)
    def w(model, ids, ctx, score, mode):
        with long_rope(model, ctx):
            return fn(model, ids, ctx, score, mode)
    return w


def _wrap_passkey(fn):
    @functools.wraps(fn)
    def w(name, model, tok, text, n=40, ctx=8192):
        with long_rope(model, ctx):
            return fn(name, model, tok, text, n=n, ctx=ctx)
    return w


def install(out_dir: str) -> None:
    os.makedirs(out_dir, exist_ok=True)
    q.OUT = out_dir
    v.OUT = out_dir                       # variants imported OUT by name; it reads the new kvq_nll file from here
    q.window_nll = _wrap_window(q.window_nll)
    v.window_nll = _wrap_window(v.window_nll)
    q.run_passkey = _wrap_passkey(q.run_passkey)
    v.run_passkey = _wrap_passkey(v.run_passkey)


def main() -> None:
    which = sys.argv[1]
    out_dir = os.environ["ADDON_RESULTS"]
    install(out_dir)
    sys.argv = [f"phi_longrope_fix {which}"] + sys.argv[2:]
    print(f"addon A: LongRoPE fix installed, results -> {out_dir}", flush=True)
    {"quality": q.main, "variants": v.main}[which]()
    with open(os.path.join(out_dir, f"fix_stats_{which}.json"), "w") as f:
        json.dump(STATS, f)
    print("fix stats", which, STATS, flush=True)


if __name__ == "__main__":
    main()
