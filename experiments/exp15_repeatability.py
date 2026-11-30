"""Exp 15 -- repeatability of the isolated baseline, with a continuous thermal log (PREREGISTRATION Amendment 28). Adapted from exp12/exp14.
Per model: 5 fresh processes x 3 consecutive requests (8K-token prompt, 32 new tokens, default prefill chunk, no ballast). Thermal state sampled every second.
Writes results/raw/exp15_repeat/*.json and results/exp15_repeatability.csv, results/exp15_thermal.csv.
"""
from __future__ import annotations

import argparse, importlib, json, os, random, subprocess, sys, threading, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from umsched import sysmon  # noqa: E402

OUT = os.path.join(ROOT, "results", "raw", "exp15_repeat")
MODELS, PROCS, REQS, CTX, GEN = ("router", "extractor", "summarizer", "reasoner"), 5, 3, 8192, 32


def child(model_key: str, path: str) -> None:
    import mlx.core as mx
    from mlx_lm import load
    from umsched.models import STACK
    from umsched.runner import CORPUS
    gen = importlib.import_module("mlx_lm.generate")
    model, tok = load(STACK[model_key].resolve()); mx.eval(model.parameters())
    ids = tok.encode(open(CORPUS).read()[:400_000])[:CTX]
    eos = list(getattr(tok, "eos_token_ids", []) or [])
    def ban(tokens, logits):
        if eos:
            logits[:, eos] = -mx.inf
        return logits
    rows = []
    for r in range(REQS):
        mx.clear_cache(); mx.reset_peak_memory(); t0 = time.perf_counter(); first = None; n = 0
        for _ in gen.stream_generate(model, tok, ids, max_tokens=GEN, logits_processors=[ban]):
            if first is None:
                first = time.perf_counter()
            n += 1
        t1 = time.perf_counter()
        rows.append(dict(req=r, ttft_s=first - t0, decode_ms=1e3 * (t1 - first) / max(1, n - 1), mlx_peak_gib=mx.get_peak_memory() / 2**30, t_wall=time.time()))
        time.sleep(2.0)
    json.dump(rows, open(path, "w"))


def parent() -> None:
    import pandas as pd
    from umsched.safety import check_cell
    os.makedirs(OUT, exist_ok=True)
    therm, stop = [], threading.Event()
    def loop():
        while not stop.is_set():
            therm.append((time.time(), sysmon.thermal_state())); time.sleep(1.0)
    threading.Thread(target=loop, daemon=True).start()
    cells = [(m, p) for m in MODELS for p in range(PROCS)]
    random.Random(1).shuffle(cells)
    rows = []
    for m, p in cells:
        v = check_cell([m], m, CTX, GEN, 0.0)
        if not v.ok:
            print("SAFETY REFUSED", m, v.detail, flush=True); continue
        if sysmon.pressure_level() >= 2:
            print("memory pressure present; waiting 30 s", flush=True); time.sleep(30)
        path = os.path.join(OUT, f"{m}_p{p}.json")
        subprocess.run([sys.executable, os.path.abspath(__file__), "--child", m, path], check=True, cwd=ROOT)
        for r in json.load(open(path)):
            rows.append(dict(model=m, proc=p, **r))
        print(m, p, [round(x["decode_ms"], 2) for x in rows[-REQS:]], flush=True)
        time.sleep(2.0)
    stop.set()
    pd.DataFrame(rows).to_csv(os.path.join(ROOT, "results", "exp15_repeatability.csv"), index=False)
    pd.DataFrame(therm, columns=["t", "state"]).to_csv(os.path.join(ROOT, "results", "exp15_thermal.csv"), index=False)
    print("OUT", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--child", nargs=2)
    a = ap.parse_args()
    child(*a.child) if a.child else parent()
