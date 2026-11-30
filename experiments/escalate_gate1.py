"""Escalating Gate 1: raise ballast stepwise until a cliff (slowdown or hard failure) appears.

Runs exp01_cliff per level as a subprocess (clean process state each time), stops one level after the
first level that shows a cliff so the shape is visible, and never exceeds --max-ballast. Resumable via
the per-level run dirs. Safety: exp01's sampler aborts a cell on swap growth > --swap-cap-gib or sustained
critical pressure; a worker death is recorded as a failure, not retried.
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "analysis"))
from summarize import load_cells  # noqa: E402


def level_has_cliff(df, level_df) -> tuple[bool, str]:
    """Cliff vs the best value for the same ctx across ALL levels measured so far (Gate 1 definition)."""
    ok = df[df.error.fillna("").astype(str).str.len() == 0]
    bad = level_df[level_df.error.fillna("").astype(str).str.len() > 0]
    if len(bad):
        why = str(bad.error.iloc[0])
        kind = "censored_by_swap_cap" if "swap" in why else "hard_failure"
        return True, f"{kind}:{why[:70]}"
    for ctx, g in ok.groupby("ctx"):
        best_m, best_p = g.dec_ms_mean.min(), g.dec_ms_p95.min()
        for _, r in g[g.ballast_gib.isin(level_df.ballast_gib.unique())].iterrows():
            if r.dec_ms_mean >= 3 * best_m or r.dec_ms_p95 >= 5 * best_p:
                return True, f"slowdown ctx={ctx} mean_ratio={r.dec_ms_mean / best_m:.1f}"
    return False, ""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--levels", default="3,4,5,6")
    ap.add_argument("--ctx", default="2048,8192,16384")
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--max-ballast", type=float, default=6.0)
    ap.add_argument("--swap-cap-gib", type=float, default=3.0)
    ap.add_argument("--prior", default="", help="glob of earlier exp01 run dirs to include as reference levels")
    ap.add_argument("--tag", default="escalate")
    a = ap.parse_args()

    prior_dirs = sorted(glob.glob(os.path.join(ROOT, "results", "raw", a.prior))) if a.prior else []
    ran, stop_after = [], False
    for lv in [float(x) for x in a.levels.split(",")]:
        if lv > a.max_ballast:
            print(f"skip ballast {lv} > max {a.max_ballast}")
            break
        cmd = [sys.executable, "-m", "experiments.exp01_cliff", "--models", "router,extractor,summarizer,reasoner",
               "--target", "reasoner", "--ballast", str(lv), "--ctx", a.ctx, "--gen", "64", "--reps", str(a.reps),
               "--cooldown", "30", "--swap-cap-gib", str(a.swap_cap_gib), "--tag", f"{a.tag}_b{lv:g}"]
        print("RUN", " ".join(cmd), flush=True)
        out = subprocess.run(cmd, cwd=ROOT, env={**os.environ, "PYTHONPATH": ROOT}, capture_output=True, text=True)
        line = [l for l in out.stdout.splitlines() if l.startswith("OUT")]
        print(out.stdout[-1500:], flush=True)
        if not line:
            print("level crashed:", out.stderr[-500:], flush=True)
            continue
        ran.append(line[0].split(" ", 1)[1])
        frames = [load_cells(d) for d in prior_dirs + ran]
        import pandas as pd
        df = pd.concat(frames, ignore_index=True)
        cliff, why = level_has_cliff(df, load_cells(ran[-1]))
        print(f"LEVEL {lv}: cliff={cliff} {why}", flush=True)
        json.dump({"levels_run": ran, "last_cliff": cliff, "why": why}, open(os.path.join(ROOT, "results", f"{a.tag}_state.json"), "w"))
        if stop_after:
            break
        if cliff:
            stop_after = True
    print("ESCALATION DONE", ran)


if __name__ == "__main__":
    main()
