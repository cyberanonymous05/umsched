"""WHY does 4-bit KV collapse on the smaller Qwen3 models, and does another quantizer avoid it? (PREREGISTRATION Amendment 24.)

Same stack, windows, prompts and scoring as experiments/second_impl_kv_quality.py (Amendment 21). 4-bit variants, all applied to post-RoPE K/V:
  k4v8   keys 4-bit, values 8-bit (per token, group 64)        sink16  baseline 4-bit but the first 4 tokens stay full precision
  k8v4   keys 8-bit, values 4-bit                               kchan   keys 4-bit PER CHANNEL over 64-token blocks (newest <64 tokens in bf16, as in KIVI), values 4-bit per token
Tasks: nll (2K and 8K, 20 windows), passkey (8K, 40 prompts), diag (key-channel outlier ratio). Writes results/second_platform/kvv_{nll,passkey,diag}_<model>.csv.
usage: python -m experiments.second_impl_kv_variants --models Qwen3-0.6B --tasks nll,passkey,diag
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from experiments.second_impl_kv_quality import CORPUS, HF, MODELS, OUT, append, prefill, step_logits  # noqa: E402
from umsched.fakequant import fake_quant  # noqa: E402

VARIANTS = ["k4v8", "k8v4", "sink16", "kchan"]
BLOCK = 64


def chan_quant(k: torch.Tensor, bits: int = 4) -> torch.Tensor:
    """Per-channel asymmetric quantization of keys: min/max over each 64-token block for every (head, channel). k: [b, h, T, d], T % 64 == 0."""
    b, h, t, d = k.shape
    x = k.float().reshape(b, h, t // BLOCK, BLOCK, d)
    lo, hi = x.amin(-2, keepdim=True), x.amax(-2, keepdim=True)
    n = float(2 ** bits - 1)
    scale = ((hi - lo) / n).clamp_min(1e-7)
    q = torch.round((x - lo) / scale).clamp(0, n)
    return (q * scale + lo).reshape(b, h, t, d).to(k.dtype)


class VarCache(DynamicCache):
    """Mirrors second_impl_kv_quality.QuantCache semantics (first chunk attends to its own full-precision K/V and is stored quantized; later chunks and decode steps see quantized K/V)."""

    def __init__(self, mode: str):
        super().__init__()
        self.mode, self.kq, self.kr = mode, {}, {}

    def update(self, k, v, layer_idx, *a, **kw):
        first = self.get_seq_length(layer_idx) == 0
        if self.mode in ("k4v8", "k8v4", "sink16"):
            kb, vb = {"k4v8": (4, 8), "k8v4": (8, 4), "sink16": (4, 4)}[self.mode]
            qk, qv = fake_quant(k, kb), fake_quant(v, vb)
            if self.mode == "sink16" and first:
                qk[..., :4, :], qv[..., :4, :] = k[..., :4, :], v[..., :4, :]
            out = super().update(qk, qv, layer_idx, *a, **kw)
            return (k, v) if first else out
        # kchan
        resid = self.kr.get(layer_idx)
        kk = k if resid is None else torch.cat([resid, k], dim=2)
        nb = kk.shape[2] // BLOCK
        if nb:
            deq = chan_quant(kk[:, :, : nb * BLOCK])
            prev = self.kq.get(layer_idx)
            self.kq[layer_idx] = deq if prev is None else torch.cat([prev, deq], dim=2)
        self.kr[layer_idx] = kk[:, :, nb * BLOCK:]
        parts = [t for t in (self.kq.get(layer_idx), self.kr[layer_idx]) if t is not None and t.shape[2] > 0]
        kfull = torch.cat(parts, dim=2)
        out = super().update(k, fake_quant(v, 4), layer_idx, *a, **kw)      # bookkeeping + quantized V; the K it stores is unused
        return (k, v) if first else (kfull, out[1])


def window_nll(model, ids, ctx, score, mode) -> float:
    cache = VarCache(mode)
    prefill(model, cache, ids[: ctx - 1])
    nll = torch.zeros((), device="cuda")
    for i in range(score):
        nll -= torch.log_softmax(step_logits(model, cache, ids[ctx - 1 + i]), -1)[ids[ctx + i]]
    return nll.item() / score


def run_nll(name, model, tok, text) -> None:
    import pandas as pd
    base = pd.read_csv(os.path.join(OUT, f"kvq_nll_{name}.csv"))
    ids = tok.encode(text[:6_000_000])
    score, windows, rows = 64, 20, []
    for ctx in (2048, 8192):
        stride = (len(ids) - ctx - score - 1) // windows
        for w in range(windows):
            win = ids[w * stride: w * stride + ctx + score]
            n16 = float(base[(base.ctx == ctx) & (base.window == w) & (base.bits == 16)].nll.iloc[0])
            n4 = float(base[(base.ctx == ctx) & (base.window == w) & (base.bits == 4)].nll.iloc[0])
            for mode in VARIANTS:
                nll = window_nll(model, win, ctx, score, mode)
                rows.append(dict(model=name, ctx=ctx, window=w, variant=mode, nll=nll, d_nll=nll - n16, base4_d_nll=n4 - n16))
            print(f"{name} nll ctx={ctx} w={w} " + " ".join(f"{r['variant']}={r['d_nll']:+.3f}" for r in rows[-4:]) + f" (base4 {n4 - n16:+.3f})", flush=True)
    append(os.path.join(OUT, "kvv_nll.csv"), rows)


def run_passkey(name, model, tok, text, n=40, ctx=8192) -> None:
    rng = np.random.default_rng(7)                                          # identical generator and order as run_passkey in second_impl_kv_quality
    filler = tok.encode(text[1_000_000:1_400_000], add_special_tokens=False)
    pre = tok.encode("There is an important pass key hidden in the text below. Memorize it.\n\n", add_special_tokens=False)
    q = tok.encode("\n\nWhat is the pass key? The pass key is", add_special_tokens=False)
    rows = []
    for t in range(n):
        key = str(int(rng.integers(10000, 100000)))
        needle = tok.encode(f"\nThe pass key is {key}. Remember it. {key} is the pass key.\n", add_special_tokens=False)
        room = ctx - len(pre) - len(needle) - len(q)
        depth = float(rng.uniform(0.1, 0.9))
        off = int(rng.integers(0, len(filler) - room))
        fill = filler[off: off + room]
        cut = int(depth * room)
        ids = pre + fill[:cut] + needle + fill[cut:] + q
        for mode in VARIANTS:
            cache = VarCache(mode)
            prefill(model, cache, ids[:-1])
            lg = step_logits(model, cache, ids[-1]); out = []
            for _ in range(8):
                nxt = int(torch.argmax(lg).item()); out.append(nxt); lg = step_logits(model, cache, nxt)
            ans = tok.decode(out)
            rows.append(dict(model=name, variant=mode, trial=t, depth=depth, key=key, answer=ans.strip(), correct=int(key in ans.replace(" ", ""))))
        print(f"{name} passkey t={t} " + " ".join(f"{r['variant']}={r['correct']}" for r in rows[-4:]), flush=True)
    append(os.path.join(OUT, "kvv_passkey.csv"), rows)


class RecCache(DynamicCache):
    def __init__(self):
        super().__init__()
        self.rec = []

    def update(self, k, v, layer_idx, *a, **kw):
        self.rec.append(k.abs().amax(dim=2).float().cpu())                  # [b, h, d]: per-channel max |key| over the tokens of this call
        return super().update(k, v, layer_idx, *a, **kw)


@torch.no_grad()
def run_diag(name, model, tok, text) -> None:
    ids = tok.encode(text[:6_000_000]); rows = []
    for w in range(5):
        seg = ids[w * 40000: w * 40000 + 2048]
        cache = RecCache()
        model(input_ids=torch.tensor([seg], device="cuda"), past_key_values=cache, use_cache=True, logits_to_keep=1)
        for layer, m in enumerate(cache.rec):
            mx = m[0]                                                       # [h, d]
            rows.append(dict(model=name, window=w, layer=layer, ratio=float((mx.amax(-1) / mx.median(-1).values.clamp_min(1e-6)).mean())))
    append(os.path.join(OUT, "kvv_diag.csv"), rows)
    print(f"{name} diag: mean max/median key-channel ratio {np.mean([r['ratio'] for r in rows]):.1f}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--tasks", default="diag,nll,passkey")
    a = ap.parse_args()
    text = open(CORPUS).read()
    for name in a.models.split(","):
        path = os.path.join(HF, name)
        tok = AutoTokenizer.from_pretrained(path)
        model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).cuda().eval()
        for task in a.tasks.split(","):
            {"nll": lambda: run_nll(name, model, tok, text), "passkey": lambda: run_passkey(name, model, tok, text),
             "diag": lambda: run_diag(name, model, tok, text)}[task]()
            print(f"== {name} {task} done", flush=True)
        del model
        torch.cuda.empty_cache()
    print("ALLDONE")


if __name__ == "__main__":
    main()
