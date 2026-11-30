"""Exp 12 -- wired-memory accounting: is the stack's memory wired, and by whom? (PREREGISTRATION Amendment 14)

One model per fresh process, no ballast. System wired memory (vm_stat) is sampled every 50 ms through the phases
baseline -> load -> generate (8,192-token prompt, 32 new tokens) -> settle (5 s) -> process exit.
Conditions:
  default : mlx-lm as shipped; stream_generate raises MLX's wired limit to max_recommended_working_set_size during generation
  nolimit : mlx-lm's wired-limit call disabled, so MLX keeps its default limit
  cap1g   : wired limit set to 1 GiB during generation
Usage: python experiments/exp12_wired_accounting.py            (parent: runs every cell in random order)
Writes results/raw/exp12_wired/<model>_<cond>_r<rep>.json and results/exp12_wired_accounting.csv.
"""
from __future__ import annotations

import argparse
import importlib
import json
import os
import random
import statistics
import subprocess
import sys
import threading
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from umsched import sysmon  # noqa: E402

OUT = os.path.join(ROOT, "results", "raw", "exp12_wired")
MODELS, CONDS, REPS = ("reasoner", "router"), ("default", "nolimit", "cap1g"), 3
CTX, GEN = 8192, 32
GIB = float(1 << 30)


class WiredSampler:
    def __init__(self, period: float = 0.05):
        self.period, self.samples, self._stop = period, [], threading.Event()
        self._t = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        while not self._stop.is_set():
            try:
                self.samples.append((time.perf_counter(), sysmon.vm_stat().get("wired", 0)))
            except Exception:
                pass
            time.sleep(self.period)

    def start(self):
        self._t.start(); return self

    def stop(self):
        self._stop.set(); self._t.join(timeout=2)


def window(samples, t0, t1):
    return [w for t, w in samples if t0 <= t <= t1]


def child(model_key: str, cond: str, path: str) -> None:
    import mlx.core as mx
    from mlx_lm import load
    from umsched.models import STACK
    from umsched.runner import CORPUS
    gen = importlib.import_module("mlx_lm.generate")
    marks, info = {}, {"cond": cond, "model": model_key}
    s = WiredSampler().start()
    time.sleep(1.0)
    marks["load_start"] = time.perf_counter()
    model, tok = load(STACK[model_key].resolve())
    mx.eval(model.parameters())
    marks["loaded"] = time.perf_counter()
    info["mlx_active_after_load"] = mx.get_active_memory()
    time.sleep(2.0)
    marks["gen_start_prep"] = time.perf_counter()
    orig = gen.maybe_set_recommended_wired_limit
    if cond == "default":
        def wrapped():
            old = orig()
            info["old_wired_limit"] = old
            return old
        gen.maybe_set_recommended_wired_limit = wrapped
    elif cond == "nolimit":
        gen.maybe_set_recommended_wired_limit = lambda: None
    elif cond == "cap1g":
        def cap():
            old = mx.set_wired_limit(1 << 30)
            info["old_wired_limit"] = old
            return old
        gen.maybe_set_recommended_wired_limit = cap
    ids = tok.encode(open(CORPUS).read()[:400_000])[:CTX]
    eos = list(getattr(tok, "eos_token_ids", []) or [])

    def ban(tokens, logits):
        if eos:
            logits[:, eos] = -mx.inf
        return logits

    mx.reset_peak_memory()
    marks["gen_start"] = time.perf_counter()
    first, n = None, 0
    for _ in gen.stream_generate(model, tok, ids, max_tokens=GEN, logits_processors=[ban]):
        if first is None:
            first = time.perf_counter()
        n += 1
    marks["gen_end"] = time.perf_counter()
    info.update(ttft_s=first - marks["gen_start"], decode_ms=1e3 * (marks["gen_end"] - first) / max(1, n - 1), n_tokens=n,
                mlx_peak=mx.get_peak_memory(), mlx_active_after_gen=mx.get_active_memory(), mlx_cache_after_gen=mx.get_cache_memory())
    time.sleep(5.0)
    marks["settled"] = time.perf_counter()
    s.stop()
    json.dump(dict(info=info, marks=marks, samples=s.samples), open(path, "w"))


def summarize(rec: dict) -> dict:
    sm, mk, info = rec["samples"], rec["marks"], rec["info"]
    base = rec["parent_baseline"]
    med = lambda xs: statistics.median(xs) if xs else float("nan")
    loaded = med(window(sm, mk["loaded"] + 0.5, mk["gen_start_prep"]))
    gen_peak = max(window(sm, mk["gen_start"], mk["gen_end"]) or [float("nan")])
    settled = med(window(sm, mk["settled"] - 2.0, mk["settled"]))
    return dict(model=info["model"], cond=info["cond"], rep=rec["rep"],
                d_wired_loaded_gib=(loaded - base) / GIB, d_wired_gen_peak_gib=(gen_peak - base) / GIB,
                d_wired_settled_gib=(settled - base) / GIB, d_wired_after_exit_gib=(rec["parent_after"] - base) / GIB,
                mlx_weights_gib=info["mlx_active_after_load"] / GIB, mlx_peak_gib=info["mlx_peak"] / GIB,
                mlx_active_after_gen_gib=info["mlx_active_after_gen"] / GIB, old_wired_limit=info.get("old_wired_limit"),
                ttft_s=info["ttft_s"], decode_ms=info["decode_ms"], n_tokens=info["n_tokens"])


def parent() -> None:
    import pandas as pd
    from umsched.safety import check_cell
    os.makedirs(OUT, exist_ok=True)
    cells = [(m, c, r) for m in MODELS for c in CONDS for r in range(REPS)]
    random.Random(0).shuffle(cells)
    rows = []
    for m, c, r in cells:
        v = check_cell([m], m, CTX, GEN, 0.0)
        if not v.ok:
            print("SAFETY REFUSED", m, c, r, v.detail, flush=True)
            continue
        if sysmon.pressure_level() >= 2:
            print("memory pressure present; waiting 30 s", flush=True)
            time.sleep(30)
        base = statistics.median(sysmon.vm_stat().get("wired", 0) for _ in range(15))
        path = os.path.join(OUT, f"{m}_{c}_r{r}.json")
        subprocess.run([sys.executable, os.path.abspath(__file__), "--child", m, c, path], check=True, cwd=ROOT)
        time.sleep(2.0)
        after = statistics.median(sysmon.vm_stat().get("wired", 0) for _ in range(15))
        rec = json.load(open(path))
        rec.update(parent_baseline=base, parent_after=after, rep=r, safety=v.detail)
        json.dump(rec, open(path, "w"))
        row = summarize(rec)
        rows.append(row)
        print(f"{m:9s} {c:8s} r{r}: d_wired load {row['d_wired_loaded_gib']:+.2f} gen-peak {row['d_wired_gen_peak_gib']:+.2f} "
              f"settled {row['d_wired_settled_gib']:+.2f} exit {row['d_wired_after_exit_gib']:+.2f} GiB | MLX weights "
              f"{row['mlx_weights_gib']:.2f} peak {row['mlx_peak_gib']:.2f} | TTFT {row['ttft_s']:.2f}s dec {row['decode_ms']:.1f}ms "
              f"| old limit {row['old_wired_limit']}", flush=True)
    out = os.path.join(ROOT, "results", "exp12_wired_accounting.csv")
    pd.DataFrame(rows).to_csv(out, index=False)
    print("OUT", out)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--child", nargs=3, metavar=("MODEL", "COND", "PATH"))
    a = ap.parse_args()
    if a.child:
        child(*a.child)
    else:
        parent()
