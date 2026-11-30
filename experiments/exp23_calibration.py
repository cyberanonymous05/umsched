"""Exp 23 -- isolated peak-memory calibration across the whole context range on macOS 27.2.1 (PREREGISTRATION Amendment 45c). One model in this process, no ballast. Run under scripts/guarded_run.py 12.
Usage: python -m experiments.exp23_calibration <name> <model dir>. Writes results/exp23/<name>.csv (peak above weights per context, KV bits, repetition)."""
import csv, importlib, os, sys
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache
from umsched import sysmon
from umsched.runner import CORPUS
gen = importlib.import_module("mlx_lm.generate")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIT, HELD = (512, 1024, 2048, 4096, 8192, 12288, 16384), (768, 1536, 3072, 6144, 10240, 14336)
name, path = sys.argv[1], sys.argv[2]
model, tok = load(path); ids_all = tok.encode(open(CORPUS).read()); eos = list(getattr(tok, "eos_token_ids", []) or [])

def ban(tokens, logits):
    if eos: logits[:, eos] = -mx.inf
    return logits

mx.clear_cache(); weights = mx.get_active_memory() / 2 ** 30; rows = []; b = sysmon.os_build(); print(name, b, f"weights {weights:.3f} GiB", flush=True)
for bits in (16, 8):
    for ctx in sorted(FIT + HELD):
        for rep in range(2):
            ids = ids_all[rep * 40_000: rep * 40_000 + ctx]; cache = make_prompt_cache(model)
            kw = dict(kv_bits=8, kv_group_size=64, quantized_kv_start=0) if bits == 8 else {}
            mx.clear_cache(); mx.reset_peak_memory()
            try:
                n = sum(1 for _ in gen.stream_generate(model, tok, ids, max_tokens=48, logits_processors=[ban], prompt_cache=cache, prefill_step_size=2048, **kw)); err = ""
            except Exception as e:
                n, err = 0, f"{type(e).__name__}: {e}"[:120]
            rows.append(dict(model=name, ctx=ctx, split="fit" if ctx in FIT else "held", bits=bits, rep=rep, tokens=ctx + n, peak_over_weights_gib=mx.get_peak_memory() / 2 ** 30 - weights, weights_gib=weights, error=err, **b))
            if rep == 0: print(name, bits, ctx, f"peak-w {rows[-1]['peak_over_weights_gib']:.3f}", err, flush=True)
            del cache
            if err: break
os.makedirs(os.path.join(ROOT, "results", "exp23"), exist_ok=True)
with open(os.path.join(ROOT, "results", "exp23", f"{name}.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)
print("OUT", name, flush=True)
