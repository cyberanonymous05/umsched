"""Numerical sensitivity of the batched NLL scoring versus the stepwise loop (Amendment 21; the stepwise loop is the one used). Needs the GPU and the downloaded bf16 models."""
import os, sys, time
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
import experiments.second_impl_kv_quality as q
name = sys.argv[1] if len(sys.argv) > 1 else "Qwen3-0.6B"
path = os.path.join(q.HF, name)
tok = AutoTokenizer.from_pretrained(path); model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).cuda().eval()
ids = tok.encode(open(q.CORPUS).read()[:3_000_000])
worst = 0.0
for ctx, off in ((2048, 100000), (8192, 150000)):
    w = ids[off: off + ctx + 64]
    for bits in (16, 8, 4):
        t0 = time.time(); a = q.window_nll(model, w, ctx, 64, bits); t1 = time.time(); b = q.window_nll_batched(model, w, ctx, 64, bits); t2 = time.time()
        worst = max(worst, abs(a - b)); print(f"{name} ctx={ctx} bits={bits}: stepwise {a:.4f} ({t1-t0:.1f}s)  batched {b:.4f} ({t2-t1:.1f}s)  diff {a-b:+.4f}")
print(f"max |stepwise - batched| = {worst:.4f} (bf16 numerics; reported as a sensitivity, not a pass/fail)")
