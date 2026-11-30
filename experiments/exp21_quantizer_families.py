"""Exp 21 -- more KV quantizer families in MLX (PREREGISTRATION Amendment 40). dNLL at 8K over 20 windows, four models, no ballast.
Variants: uniform 4-bit with group 32 and 128 (mlx-lm QuantizedKVCache; the main study used 64), and 'okeep': the four keys channels per head with the largest magnitude in the first chunk stay in bf16, the rest are quantized per token (4-bit, group 64),
values 4-bit per token (a simple dense-and-sparse-style scheme; QUALITY ONLY: it is fake quantization, memory is not saved).
Writes results/exp21_quantizer_families.csv."""
from __future__ import annotations
import csv, importlib, os
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import KVCache, make_prompt_cache
from umsched.models import STACK
from umsched.runner import CORPUS

gen = importlib.import_module("mlx_lm.generate")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CTX, STEP, TOPK = 8192, 2048, 4


def fq(x, bits, group=64):
    w, s, b = mx.quantize(x, group_size=group, bits=bits)
    return mx.dequantize(w, s, b, group_size=group, bits=bits)


class OutlierKeepCache(KVCache):
    def __init__(self):
        super().__init__(); self.mask = None

    def update_and_fetch(self, keys, values):
        first = self.mask is None
        if first:
            d = keys.shape[-1]
            idx = mx.argpartition(-mx.abs(keys).max(axis=2), TOPK - 1, axis=-1)[..., :TOPK]           # [B,H,TOPK]
            self.mask = (idx[..., None] == mx.arange(d)).any(axis=2)[:, :, None, :]                     # [B,H,1,d]
        kq = mx.where(self.mask, keys, fq(mx.where(self.mask, mx.zeros_like(keys), keys), 4))
        out = super().update_and_fetch(kq, fq(values, 4))
        return (keys, values) if first else out


def make_cache(model, v):
    return [OutlierKeepCache() for _ in model.layers] if v == "okeep" else make_prompt_cache(model)


def window_nll(model, ids, v):
    cache = make_cache(model, v); group = {"u4g32": 32, "u4g128": 128}.get(v, 64); kb = 4 if v.startswith("u4") else None
    pre = mx.array(ids[: CTX - 1])[None]
    for s in range(0, CTX - 1, STEP):
        model(pre[:, s:s + STEP], cache=cache); gen.maybe_quantize_kv_cache(cache, 0, group, kb); mx.eval([c.state for c in cache])
    nll = 0.0
    for i in range(64):
        lg = model(mx.array([[ids[CTX - 1 + i]]]), cache=cache)[:, -1, :].astype(mx.float32); gen.maybe_quantize_kv_cache(cache, 0, group, kb)
        lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True); nll -= lp[0, ids[CTX + i]].item()
    return nll / 64


def main():
    text = open(CORPUS).read()[:6_000_000]; rows = []
    for key, spec in STACK.items():
        model, tok = load(spec.resolve()); ids = tok.encode(text); hd = getattr(model.args, 'head_dim', None) or model.args.hidden_size // model.args.num_attention_heads; stride = (len(ids) - CTX - 65) // 20
        for w in range(20):
            win = ids[w * stride: w * stride + CTX + 64]; base = window_nll(model, win, "fp16")
            for v in ("u4g32", "u4g128", "okeep"):
                if v == "u4g128" and hd % 128:
                    continue                                                  # head dim 64 (Llama-3.2-1B) cannot hold a group of 128
                rows.append(dict(model=key, window=w, variant=v, d_nll=window_nll(model, win, v) - base))
            print(key, w, " ".join(f"{r['variant']}={r['d_nll']:+.3f}" for r in rows[-3:]), flush=True)
        del model; mx.clear_cache()
    with open(os.path.join(ROOT, "results", "exp21_quantizer_families.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("OUT", flush=True)


if __name__ == "__main__":
    main()
