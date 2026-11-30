"""Exp 20 -- passkey retrieval and an ablation of the per-channel key cache in MLX (PREREGISTRATION Amendment 38). One model at a time, no ballast.
Passkey: same generator and prompt format as the PyTorch study (40 prompts, 8K context, 5-digit key at a random depth, greedy 8 tokens), variants fp16 / uniform4 (mlx-lm QuantizedKVCache, group 64) / chan4 (per-channel 4-bit keys, 64-token blocks, 4-bit values).
Ablation (NLL, 20 windows at 8K as exp17): chan keys 3-bit and 2-bit (block 64), and 4-bit keys with blocks of 32 and 128, on the two models whose uniform 4-bit cache collapses.
Writes results/exp20_passkey.csv and results/exp20_ablation.csv."""
from __future__ import annotations
import csv, importlib, os, sys
import mlx.core as mx, numpy as np
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache
from umsched.chancache import ChannelQuantKVCache
from umsched.models import STACK
from umsched.runner import CORPUS

gen = importlib.import_module("mlx_lm.generate")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CTX, STEP = 8192, 2048


def make_cache(model, v):
    if v == "chan4": return [ChannelQuantKVCache(4, 4) for _ in model.layers]
    if v.startswith("chk"):                                   # chk{bits}b{block}: per-channel keys with that many bits and block size, 4-bit values
        bits, block = v[3:].split("b"); return [ChannelQuantKVCache(int(bits), 4, 64, int(block)) for _ in model.layers]
    return make_prompt_cache(model)


def prefill(model, cache, ids, kb):
    pre = mx.array(ids)[None]
    for s in range(0, pre.shape[1], STEP):
        model(pre[:, s:s + STEP], cache=cache); gen.maybe_quantize_kv_cache(cache, 0, 64, kb); mx.eval([c.state for c in cache])


def passkey(model, tok, text, name, n=40):
    rng = np.random.default_rng(7)
    filler = tok.encode(text[1_000_000:1_400_000], add_special_tokens=False)
    pre = tok.encode("There is an important pass key hidden in the text below. Memorize it.\n\n", add_special_tokens=False)
    q = tok.encode("\n\nWhat is the pass key? The pass key is", add_special_tokens=False)
    rows = []
    for t in range(n):
        key = str(int(rng.integers(10000, 100000)))
        needle = tok.encode(f"\nThe pass key is {key}. Remember it. {key} is the pass key.\n", add_special_tokens=False)
        room = CTX - len(pre) - len(needle) - len(q); depth = float(rng.uniform(0.1, 0.9)); off = int(rng.integers(0, len(filler) - room))
        fill = filler[off: off + room]; cut = int(depth * room); ids = pre + fill[:cut] + needle + fill[cut:] + q
        for v in ("fp16", "uniform4", "chan4"):
            cache = make_cache(model, v); kb = 4 if v == "uniform4" else None
            prefill(model, cache, ids[:-1], kb)
            nxt, out = ids[-1], []
            for _ in range(8):
                lg = model(mx.array([[nxt]]), cache=cache)[:, -1, :]; gen.maybe_quantize_kv_cache(cache, 0, 64, kb)
                nxt = int(mx.argmax(lg, axis=-1).item()); out.append(nxt)
            ans = tok.decode(out)
            rows.append(dict(model=name, variant=v, trial=t, depth=depth, key=key, answer=ans.strip(), correct=int(key in ans.replace(" ", ""))))
        print(name, "passkey", t, " ".join(f"{r['variant']}={r['correct']}" for r in rows[-3:]), flush=True)
    return rows


def window_nll(model, ids, v):
    cache = make_cache(model, v); kb = 4 if v == "uniform4" else None
    prefill(model, cache, ids[:CTX - 1], kb); nll = 0.0
    for i in range(64):
        lg = model(mx.array([[ids[CTX - 1 + i]]]), cache=cache)[:, -1, :].astype(mx.float32); gen.maybe_quantize_kv_cache(cache, 0, 64, kb)
        lp = lg - mx.logsumexp(lg, axis=-1, keepdims=True); nll -= lp[0, ids[CTX + i]].item()
    return nll / 64


def main():
    text = open(CORPUS).read()[:6_000_000]; pk, ab = [], []
    for key in ("router", "extractor", "summarizer", "reasoner"):
        model, tok = load(STACK[key].resolve()); pk += passkey(model, tok, text, key)
        if key in ("router", "summarizer"):                         # Qwen3-0.6B and Qwen3-1.7B, the models whose uniform 4-bit cache collapses
            ids = tok.encode(text); stride = (len(ids) - CTX - 64 - 1) // 20
            for w in range(20):
                win = ids[w * stride: w * stride + CTX + 64]; base = window_nll(model, win, "fp16")
                for v in ("chk3b64", "chk2b64", "chk4b32", "chk4b128"):
                    ab.append(dict(model=key, window=w, variant=v, d_nll=window_nll(model, win, v) - base))
                print(key, "ablation", w, " ".join(f"{r['variant']}={r['d_nll']:+.3f}" for r in ab[-4:]), flush=True)
        del model; mx.clear_cache()
    for nm, rows in (("passkey", pk), ("ablation", ab)):
        with open(os.path.join(ROOT, "results", f"exp20_{nm}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("OUT", flush=True)


if __name__ == "__main__":
    main()
