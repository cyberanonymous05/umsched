"""Third-version intervals: every mean is reported with a 95% t interval over its independent unit (seed or window),
paired proportions with the Tango score interval (analysis/kv_noninferiority.py). No new runs; reads archived files.

Usage: python3 analysis/round3_numbers.py [RAW_DIR]   (RAW_DIR defaults to results/raw; the exp04 recipe rows live there)
Writes results/round3_numbers.json.
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "analysis"))
from stats import t_ci  # noqa: E402

R = os.path.join(ROOT, "results")
RAW = sys.argv[1] if len(sys.argv) > 1 else os.path.join(R, "raw")
MODELS = {"router": "Qwen3-0.6B", "extractor": "Llama-3.2-1B", "summarizer": "Qwen3-1.7B", "reasoner": "Qwen3-4B"}
HF = {"router": "Qwen3-0.6B", "extractor": "Llama-3.2-1B-Instruct", "summarizer": "Qwen3-1.7B", "reasoner": "Qwen3-4B"}


def mci(x) -> list:
    x = np.asarray(x, float)
    lo, hi = t_ci(x)
    return [round(float(x.mean()), 4), round(lo, 4), round(hi, 4), int(len(x))]


def seed_diff(d: pd.DataFrame, a: str, b: str, metric: str) -> dict:
    """Loads averaged within a seed; t interval and exact Wilcoxon over seeds."""
    s = d[d.policy.isin([a, b])].groupby(["seed", "policy"])[metric].mean().unstack()
    v = (s[a] - s[b]).dropna().to_numpy(float)
    out = dict(zip(["mean", "lo", "hi", "n_seeds"], mci(v)))
    out["n_lower"] = int((v < 0).sum())
    out["wilcoxon_p"] = round(float(stats.wilcoxon(v).pvalue), 4) if np.any(v != 0) else None
    return out


def main() -> None:
    out: dict = {}

    # (1) KV quality at 8K, Mac: t over windows (quality_table.csv is regenerated with t intervals by quality_table.py)
    q = pd.read_csv(os.path.join(R, "quality_table.csv"))
    k8 = q[q.config == "kv8bit"]
    out["mac_kv8_max_abs_dnll"] = round(float(k8.dnll.abs().max()), 4)
    out["mac_kv8_max_upper"] = round(float(k8.hi.max()), 4)
    out["mac_kv4_min_dnll"] = round(float(q[q.config == "kv4bit"].dnll.min()), 3)

    # (2) chunk-256 recipe quality (8K, 20 windows), from the raw exp04 recipe rows
    rec = {}
    for m in MODELS:
        fs = sorted(glob.glob(os.path.join(RAW, f"exp04_recipe_{m}_*.csv")))
        if not fs:
            continue
        r = pd.concat([pd.read_csv(f) for f in fs])
        r = r[(r.step == 256)]
        base = r[r.bits == 16].set_index("window").nll
        x = (r[r.bits == 8].set_index("window").nll - base).dropna()
        rec[MODELS[m]] = mci(x)
    out["chunk256_kv8_dnll"] = rec

    # (3) PyTorch replication (RTX 3090), t over windows
    rep = {}
    for m, hf in HF.items():
        fp = os.path.join(R, "second_platform", f"kvq_nll_{hf}.csv")
        if os.path.exists(fp):
            k = pd.read_csv(fp)
            for (ctx, bits), g in k[k.bits != 16].groupby(["ctx", "bits"]):
                rep[f"{MODELS[m]}|{ctx}|{bits}"] = mci(g.d_nll)
    out["pytorch_kv"] = rep
    out["pytorch_kv8_max_upper"] = max(v[2] for k_, v in rep.items() if k_.endswith("|8"))
    out["pytorch_kv4_min_lower"] = min(v[1] for k_, v in rep.items() if k_.endswith("|4"))

    # (4) rotating window: excess over an equal-length truncation, t over windows
    an = pd.read_csv(os.path.join(R, "exp09_window_anomaly.csv")).pivot_table(index=["model", "window_idx"], columns="cond", values="nll")
    out["window_excess_over_trunc"] = {MODELS[m]: mci(an.loc[m, "window"] - an.loc[m, "trunc"]) for m in MODELS}
    out["window_trunc_cost"] = {MODELS[m]: mci(an.loc[m, "trunc"] - an.loc[m, "full"]) for m in MODELS}

    # (5) held-out 4 GiB comparison: t over seeds for every policy (archived by revision_policy_extras.py)
    t = pd.read_csv(os.path.join(R, "revision_policy_extras.csv")).set_index("policy")
    out["heldout_t"] = {p: {mt: [round(float(t.loc[p, mt + s]), 4) for s in ("_diff", "_lo", "_hi")] + [int(t.loc[p, mt + "_nlower"])]
                            for mt in ("slo_offered", "slo_served", "slo_decode")}
                        for p in t.index if p != "unmanaged"}

    # (6) Study B (eight seeds, two loads each): t over seeds
    sb = os.path.join(RAW, "exp03_studyB_heldout", "cells.csv")
    if os.path.exists(sb):
        d = pd.read_csv(sb)
        out["studyB"] = {f"{a}_vs_{b}_{mt}": seed_diff(d, a, b, mt)
                         for a, b in (("ar_tuned", "unmanaged"), ("ar_tuned", "lod_3.6"), ("lod_3.6", "unmanaged"))
                         for mt in ("slo_attain", "c_on_p95")}

    # (7) synthetic cold-page probe in the held-out cells: t over seeds
    hp = os.path.join(RAW, "exp03_heldout_hw_merged", "cells.csv")
    if os.path.exists(hp):
        d = pd.read_csv(hp)
        out["probe_cold_p99"] = {p: seed_diff(d, p, "unmanaged", "v_cold_p99_ms") for p in ("load_on_demand", "fixedkv8", "pressure_aware_tuned")}

    path = os.path.join(R, "round3_numbers.json")
    json.dump(out, open(path, "w"), indent=1)
    print(json.dumps(out, indent=1))
    print("->", path)


if __name__ == "__main__":
    main()
