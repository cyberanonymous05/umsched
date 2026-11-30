"""Exp 24a -- constant load for an hour (PREREGISTRATION Amendment 47a): all four models resident in one process, one fixed 2K-token prompt and 128 tokens per model, cycled back to back, so load cannot explain drift.
Usage: python -m experiments.exp24_sustained <seconds>. Writes results/exp24_constant.csv. Run under caffeinate, scripts/guarded_run.py and scripts/power_thermal_logger.py."""
import csv, importlib, os, sys, time
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache
from umsched.models import STACK
from umsched.runner import CORPUS
gen = importlib.import_module("mlx_lm.generate")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); dur = float(sys.argv[1]); text = open(CORPUS).read()[:400_000]; M = {}
for k, s in STACK.items():
    m, t = load(s.resolve()); M[k] = (m, t, t.encode(text)[:2048], list(getattr(t, "eos_token_ids", []) or []))
t0, rows, it = time.time(), [], 0
with open(os.path.join(ROOT, "results", "exp24_constant.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=["iter", "t_unix", "t_rel", "model", "ttft_s", "decode_tps", "n"]); w.writeheader()
    while time.time() - t0 < dur:
        for k, (m, t, ids, eos) in M.items():
            def ban(tokens, logits):
                if eos: logits[:, eos] = -mx.inf
                return logits
            a = time.perf_counter(); tt = None; n = 0
            for _ in gen.stream_generate(m, t, ids, max_tokens=128, logits_processors=[ban], prompt_cache=make_prompt_cache(m)):
                if tt is None: tt = time.perf_counter() - a
                n += 1
            w.writerow(dict(iter=it, t_unix=time.time(), t_rel=time.time() - t0, model=k, ttft_s=tt, decode_tps=(n - 1) / (time.perf_counter() - a - tt), n=n)); f.flush()
        it += 1
        if it % 25 == 0: print("iter", it, f"{time.time() - t0:.0f}s", flush=True)
print("OUT", flush=True)
