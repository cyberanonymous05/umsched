"""Assemble results/SUMMARY.md: verdicts per PREREGISTRATION.md plus links to every table/figure.
Facts and verdicts only -- no manuscript prose."""
from __future__ import annotations

import glob
import json
import os
import subprocess
import sys
import time

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "analysis"))


def sh(cmd: list[str]) -> str:
    return subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True, env={**os.environ, "PYTHONPATH": ROOT}).stdout


def main() -> None:
    L = [f"# Results summary (generated {time.strftime('%Y-%m-%d %H:%M')})", ""]
    L += ["## Gate 1 -- cliff existence (single target, exp01)", ""]
    for d in sorted(glob.glob(os.path.join(ROOT, "results", "raw", "exp01_*"))):
        if not os.path.isdir(d):
            continue
        out = sh([sys.executable, "analysis/gate.py", d])
        L += [f"### {os.path.basename(d)}", "```", out.strip(), "```", ""]
    fit = os.path.join(ROOT, "results", "overcommit_fit.json")
    if os.path.exists(fit):
        L += ["## Overcommit fit", "```", open(fit).read(), "```", ""]
    qt = os.path.join(ROOT, "results", "quality_table.csv")
    if os.path.exists(qt):
        L += ["## KV quality (dNLL vs full fp16 cache; bound 0.05)", "", pd.read_csv(qt).round(3).to_markdown(index=False), ""]
    for run in sorted(glob.glob(os.path.join(ROOT, "results", "raw", "exp03_*"))):
        cells = os.path.join(run, "cells.csv")
        if os.path.exists(cells):
            df = pd.read_csv(cells)
            g = df.groupby(["ballast", "load", "policy"]).agg(
                n=("seed", "count"), slo=("slo_attain", "mean"), ttft_p95_ms=("ttft_p95", "mean"),
                goodput=("goodput_tps", "mean"), shed=("shed", "sum"), err=("errors", "sum"),
                abort=("aborted", "sum")).round(3)
            L += [f"## {os.path.basename(run)}", "", g.reset_index().to_markdown(index=False), ""]
            v = [c for c in df.columns if c.startswith("v_")]
            if v:
                L += ["Victim (foreground app) stall metrics:", "",
                      df.groupby(["ballast", "load", "policy"])[v].mean().round(3).reset_index().to_markdown(index=False), ""]
            gv = os.path.join(run, "tables", "gate2_verdict.txt")
            if os.path.exists(gv):
                L += ["Gate 2:", "```", open(gv).read().strip(), "```", ""]
    for pth in sorted(glob.glob(os.path.join(ROOT, "results", "raw", "exp03_studyB_*", "studyB_verdict.json"))):
        v = json.load(open(pth))
        L += [f"## Study B verdict ({os.path.relpath(pth, ROOT)})", "", "```", json.dumps(v["verdict"], indent=1), "```", ""]
    for name, title in (("footprint_predictor_eval.csv", "Footprint predictor (held-out requests)"),):
        pth = os.path.join(ROOT, "results", name)
        if os.path.exists(pth):
            L += [f"## {title}", "", pd.read_csv(pth).to_markdown(index=False), ""]
    sc = os.path.join(ROOT, "results", "selfcheck_knobs.json")
    if os.path.exists(sc):
        L += ["## Knob self-check (hardware)", "```", open(sc).read().strip(), "```", ""]
    kf = os.path.join(ROOT, "results", "known_failures.json")
    if os.path.exists(kf):
        L += ["## Known failures (not representable as cells)", "```", open(kf).read().strip(), "```", ""]
    for name, title in (("gate1_aggregate.csv", "Gate 1 aggregate (single target; mean over reps)"),
                        ("exp06_kv_memory.csv", "Exp 06: KV precision vs memory (isolated)"),
                        ("exp07_mmlu_summary.csv", "Exp 07: MMLU accuracy under KV precision (paired McNemar vs 16-bit)"),
                        ("exp08_kv8_prefill.csv", "Exp 08: 8-bit KV vs prefill chunk size (peak, steady KV, TTFT, decode)"),
                        ("recipe_quality_nll.csv", "Recipe quality: dNLL of 8-bit KV at prefill chunk 256 (8K ctx, 20 windows)"),
                        ("exp07_mmlu_summary_step256.csv", "Recipe quality: MMLU, 8-bit KV at prefill chunk 256"),
                        ("sensitivity_slo.csv", "Sensitivity of held-out conclusions to the SLO definition")):
        pth = os.path.join(ROOT, "results", name)
        if os.path.exists(pth):
            t = pd.read_csv(pth)
            if name == "exp08_kv8_prefill.csv":
                t = t.groupby(["model", "ctx", "bits", "step"])[["peak_over_weights_gb", "steady_kv_gb", "ttft_s", "decode_ms"]].mean().round(3).reset_index()
            if name == "exp06_kv_memory.csv":
                t = t.groupby(["model", "ctx", "bits"])[["peak_over_weights_gb", "ttft_s", "decode_ms"]].mean().round(3).reset_index()
            L += [f"## {title}", "", t.round(3).to_markdown(index=False), ""]
    for pth in sorted(glob.glob(os.path.join(ROOT, "results", "sim_*_pooled.csv"))):
        L += [f"## SIMULATION (crash modelled): {os.path.basename(pth)}", "", pd.read_csv(pth).to_markdown(index=False), ""]
    for pth in sorted(glob.glob(os.path.join(ROOT, "results", "raw", "*", "victim_pareto.csv"))):
        L += [f"## Collateral-damage table: {os.path.relpath(pth, ROOT)}", "", pd.read_csv(pth).round(3).to_markdown(index=False), ""]
    L += ["## Figures", ""] + [f"- {os.path.relpath(p, ROOT)}" for p in sorted(glob.glob(os.path.join(ROOT, "results", "raw", "*", "*.png")) + glob.glob(os.path.join(ROOT, "results", "*.png")))]
    open(os.path.join(ROOT, "results", "SUMMARY.md"), "w").write("\n".join(L) + "\n")
    print("wrote results/SUMMARY.md")


if __name__ == "__main__":
    main()
