"""Exp 22 -- learned-codebook (KVQuant-style) and rotation-based KV quantizers (PREREGISTRATION Amendment 46). QUALITY ONLY (fake quantization). One model at a time, no ballast.
NLL: the 20 windows of exp17/exp21 (8K context, 64 scored tokens, WikiText-103 test). Calibration text is the WikiText-103 validation split (16 x 512 tokens), disjoint from evaluation.
Passkey: the generator of exp20 (8K, seed 7), 20 prompts. Writes results/exp22_nll.csv and results/exp22_passkey.csv. --smoke runs only near-lossless sanity variants on one window."""
from __future__ import annotations
import argparse, csv, importlib, json, os, time
import mlx.core as mx, numpy as np
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache
from umsched import sysmon
from umsched.models import STACK
from umsched.quantcaches import FakeCache, calibrate, kvquant_fq, rotated_fq, uniform_fq
from umsched.runner import CORPUS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CTX, STEP, GEN = 8192, 2048, 64
VARIANTS = ("ctrl_u4g64", "had4", "kvq_u", "kvq_nl", "kvq_nl_noout")


def make_cache(model, v, cal, hd):
    if v == "fp16": return make_prompt_cache(model)
    out = []
    for i, l in enumerate(model.layers):
        r = l.self_attn.rope
        fq = {"ctrl_u4g64": lambda: (lambda k, x, off: (uniform_fq(k), uniform_fq(x))), "had4": lambda: rotated_fq(hd), "had8": lambda: rotated_fq(hd, 8),
              "kvq_u": lambda: kvquant_fq(r, cal[i], codebook=False), "kvq_nl": lambda: kvquant_fq(r, cal[i]), "kvq_nl_noout": lambda: kvquant_fq(r, cal[i], outliers=False),
              "kvq_u256": lambda: kvquant_fq(r, cal[i], codebook=False, levels=256)}[v]()
        out.append(FakeCache(fq))
    return out


def prefill(model, cache, ids):
    for s in range(0, len(ids), STEP):
        model(mx.array(ids[s:s + STEP])[None], cache=cache); mx.eval([c.state for c in cache])


def window_nll(model, ids, v, cal, hd):
    cache = make_cache(model, v, cal, hd); prefill(model, cache, ids[:CTX - 1]); nll = 0.0
    for i in range(GEN):
        lg = model(mx.array([[ids[CTX - 1 + i]]]), cache=cache)[:, -1, :].astype(mx.float32)
        nll -= (lg[0, ids[CTX + i]] - mx.logsumexp(lg[0])).item()
    return nll / GEN


def passkey(model, tok, text, name, cal, hd, variants, n):
    rng = np.random.default_rng(7); filler = tok.encode(text[1_000_000:1_400_000], add_special_tokens=False); rows = []
    pre = tok.encode("There is an important pass key hidden in the text below. Memorize it.\n\n", add_special_tokens=False)
    q = tok.encode("\n\nWhat is the pass key? The pass key is", add_special_tokens=False)
    for t in range(n):
        key = str(int(rng.integers(10000, 100000))); needle = tok.encode(f"\nThe pass key is {key}. Remember it. {key} is the pass key.\n", add_special_tokens=False)
        room = CTX - len(pre) - len(needle) - len(q); depth = float(rng.uniform(0.1, 0.9)); off = int(rng.integers(0, len(filler) - room)); cut = int(depth * room)
        ids = pre + filler[off: off + cut] + needle + filler[off + cut: off + room] + q
        for v in variants:
            cache = make_cache(model, v, cal, hd); prefill(model, cache, ids[:-1]); nxt, out = ids[-1], []
            for _ in range(8):
                nxt = int(mx.argmax(model(mx.array([[nxt]]), cache=cache)[0, -1]).item()); out.append(nxt)
            ans = tok.decode(out); rows.append(dict(model=name, variant=v, trial=t, key=key, answer=ans.strip(), correct=int(key in ans.replace(" ", ""))))
        print(name, "passkey", t, " ".join(f"{r['variant']}={r['correct']}" for r in rows[-len(variants):]), flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--smoke", action="store_true"); a = ap.parse_args()
    text = open(CORPUS).read()[:6_000_000]; val = open(os.path.join(ROOT, "results", "data", "wikitext103_validation.txt")).read(); nl, pk = [], []
    print("env", json.dumps(dict(**sysmon.os_build(), power=sysmon.power_state(), thermal=sysmon.notify_state(), mlx=mx.__version__)), flush=True)
    for key, spec in STACK.items():
        if a.smoke and key not in ("router", "extractor"): continue
        model, tok = load(spec.resolve()); ar = model.args; hd = getattr(ar, "head_dim", None) or ar.hidden_size // ar.num_attention_heads
        vids = tok.encode(val, add_special_tokens=False); st = (len(vids) - 512) // 16; seqs = [vids[j * st: j * st + 512] for j in range(2 if a.smoke else 16)]
        t0 = time.time(); mx.reset_peak_memory(); cal = calibrate(model, seqs); print(key, f"calibrated {time.time() - t0:.0f}s peak {mx.get_peak_memory() / 2**30:.2f} GiB wired {sysmon.wired_bytes_fast() / 2**30:.2f}", flush=True)
        ids = tok.encode(text); stride = (len(ids) - CTX - GEN - 1) // 20; vs = ("kvq_u256", "had8") if a.smoke else VARIANTS
        for w in range(1 if a.smoke else 20):
            win = ids[w * stride: w * stride + CTX + GEN]; t0 = time.time(); base = window_nll(model, win, "fp16", cal, hd)
            for v in vs: nl.append(dict(model=key, window=w, variant=v, nll_fp16=base, d_nll=window_nll(model, win, v, cal, hd) - base))
            print(key, w, f"fp16={base:.3f}", " ".join(f"{r['variant']}={r['d_nll']:+.3f}" for r in nl[-len(vs):]), f"({time.time() - t0:.0f}s)", flush=True)
        if not a.smoke: pk += passkey(model, tok, text, key, cal, hd, ("fp16", "had4", "kvq_nl"), 20)
        del model, cal; mx.clear_cache()
    if a.smoke: return
    for nm, rows in (("nll", nl), ("passkey", pk)):
        with open(os.path.join(ROOT, "results", f"exp22_{nm}.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
    print("OUT", flush=True)


if __name__ == "__main__":
    main()
