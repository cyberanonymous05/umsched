"""Exp 19 -- does the macOS GPU wired-memory limit (sysctl iogpu.wired_limit_mb) cap the stack's wired memory? (PREREGISTRATION Amendment 37)
One model (reasoner), 8K-token prompt, 32 new tokens, fresh process per run, no ballast, wired memory sampled every 50 ms; records Metal's max_recommended_working_set_size, the current sysctl value
and any error. Run once per limit setting that the user applied with sudo (the script only READS the sysctl). Usage: python -m experiments.exp19_iogpu_limit --label limit4096 --reps 3
Writes results/exp19_iogpu_<label>.csv."""
from __future__ import annotations
import argparse, json, os, subprocess, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from umsched import sysmon  # noqa: E402
GIB = float(1 << 30)


def child(path):
    import mlx.core as mx
    from mlx_lm import load
    import importlib
    from umsched.models import STACK
    from umsched.runner import CORPUS
    gen = importlib.import_module("mlx_lm.generate")
    info = dict(max_recommended=mx.metal.device_info().get("max_recommended_working_set_size"))
    samples, stop = [], [False]
    import threading
    def loop():
        while not stop[0]:
            samples.append((time.perf_counter(), sysmon.wired_bytes_fast())); time.sleep(0.05)
    th = threading.Thread(target=loop, daemon=True); th.start()
    try:
        model, tok = load(STACK["reasoner"].resolve()); mx.eval(model.parameters())
        ids = tok.encode(open(CORPUS).read()[:400_000])[:8192]
        eos = list(getattr(tok, "eos_token_ids", []) or [])
        def ban(t, l):
            if eos: l[:, eos] = -mx.inf
            return l
        mx.reset_peak_memory(); n = 0; t0 = time.perf_counter()
        for _ in gen.stream_generate(model, tok, ids, max_tokens=32, logits_processors=[ban]):
            n += 1
        info.update(ok=True, tokens=n, seconds=time.perf_counter() - t0, mlx_peak_gib=mx.get_peak_memory() / GIB)
    except BaseException as e:                                    # an out-of-memory error is a result, not a failure of the script
        info.update(ok=False, error=f"{type(e).__name__}: {str(e)[:300]}")
    stop[0] = True; time.sleep(0.2)
    info["wired_max_gib"] = max(w for _, w in samples) / GIB
    json.dump(info, open(path, "w"))


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--label", required=True); ap.add_argument("--reps", type=int, default=3); ap.add_argument("--child"); a = ap.parse_args()
    if a.child:
        child(a.child); return
    from umsched.safety import check_cell
    import pandas as pd
    lim = subprocess.run(["sysctl", "-n", "iogpu.wired_limit_mb"], capture_output=True, text=True).stdout.strip()
    v = check_cell(["reasoner"], "reasoner", 8192, 32, 0.0)
    if not v.ok:
        print("SAFETY REFUSED", v.detail); return
    rows = []
    for r in range(a.reps):
        base = sysmon.wired_bytes_fast()
        path = os.path.join(ROOT, "results", "raw", f"exp19_{a.label}_r{r}.json"); os.makedirs(os.path.dirname(path), exist_ok=True)
        subprocess.run([sys.executable, os.path.abspath(__file__), "--label", a.label, "--child", path], check=True, cwd=ROOT)
        d = json.load(open(path)); d.update(label=a.label, rep=r, sysctl_mb=lim, wired_increase_gib=d["wired_max_gib"] - base / GIB); rows.append(d)
        print(a.label, r, {k: (round(x, 2) if isinstance(x, float) else x) for k, x in d.items()}, flush=True); time.sleep(3)
    pd.DataFrame(rows).to_csv(os.path.join(ROOT, "results", f"exp19_iogpu_{a.label}.csv"), index=False); print("OUT")


if __name__ == "__main__":
    main()
