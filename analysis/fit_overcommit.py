"""Fit the overcommit model from Exp 01 data: how does latency respond to demand/capacity?

rho = demand / capacity, demand = resident weights + target workspace + KV(ctx); capacity = RAM available
right after the ballast was wired and before any model loaded (measured per cell). Output
results/overcommit_fit.json is read by the simulator sweeps. If no cliff is observed, the fit says so
(kappa = 0, fail_rho = None, rho_max_observed = ...) instead of inventing one.
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "analysis"))
from summarize import load_cells  # noqa: E402
from umsched.models import STACK  # noqa: E402
from umsched.policies import ACT_GIB, WEIGHTS_GIB  # noqa: E402

GIB = 2**30


def build(run_dirs: list[str]) -> pd.DataFrame:
    rows = []
    for d in run_dirs:
        df = load_cells(d)
        for cell_dir in sorted(glob.glob(os.path.join(d, "*"))):
            mp = os.path.join(cell_dir, "meta.json")
            if not os.path.exists(mp):
                continue
            m = json.load(open(mp))
            cap = m.get("avail_after_ballast") or m.get("avail_after_load")
            if not cap:
                continue
            models, target, ctx = m["models"], m["target"], m["ctx"]
            demand = sum(WEIGHTS_GIB[k] for k in models) + ACT_GIB[target] + \
                (ctx + m["gen"]) * STACK[target].kv_bytes_per_token(m.get("kv_bits") or 16) / GIB
            sub = df[df.cell == m["cell"]]
            ok = sub[sub.error.fillna("").astype(str).str.len() == 0]
            rows.append(dict(run=os.path.basename(d), cell=m["cell"], ballast=m["ballast_gib"], ctx=ctx,
                             cap_gib=cap / GIB, demand_gib=demand, rho=demand / (cap / GIB),
                             dec_ms=ok.dec_ms_mean.mean() if len(ok) else np.nan,
                             dec_p95=ok.dec_ms_p95.mean() if len(ok) else np.nan,
                             ttft_ms=ok.ttft_ms.mean() if len(ok) else np.nan,
                             failed=bool(m.get("aborted") or m.get("cell_error") or len(sub) == 0 or
                                         sub.error.fillna("").astype(str).str.len().gt(0).any() or not m.get("load_ok", True)),
                             swap_max=sub.swap_max_gib.max() if "swap_max_gib" in sub else np.nan))
    # failures that left no cell directory (e.g. the kernel panic): capacity borrowed from a same-ballast cell
    kf = os.path.join(ROOT, "results", "known_failures.json")
    if os.path.exists(kf) and rows:
        base = pd.DataFrame(rows)
        for k in json.load(open(kf)):
            ref = base[base.ballast == k["ballast_gib"]]
            if ref.empty:
                continue
            cap = float(ref.cap_gib.mean())
            demand = sum(WEIGHTS_GIB[m] for m in ("router", "extractor", "summarizer", "reasoner")) + ACT_GIB[k["target"]] + \
                (k["ctx"] + 64) * STACK[k["target"]].kv_bytes_per_token(16) / GIB
            rows.append(dict(run="known_failures", cell=f"b{k['ballast_gib']:g}_c{k['ctx']}", ballast=k["ballast_gib"], ctx=k["ctx"],
                             cap_gib=cap, demand_gib=demand, rho=demand / cap, dec_ms=np.nan, dec_p95=np.nan, ttft_ms=np.nan,
                             failed=True, swap_max=np.nan))
    return pd.DataFrame(rows)


def fit(t: pd.DataFrame) -> dict:
    t = t.copy()
    t["ratio"] = t.dec_ms / t.groupby("ctx").dec_ms.transform("min")
    out = dict(n_cells=int(len(t)), rho_min=float(t.rho.min()), rho_max_observed=float(t.rho.max()),
               failures=t[t.failed][["cell", "rho"]].to_dict("records"))
    ok = t[~t.failed & t.ratio.notna()]
    knee = ok[ok.ratio >= 1.5]
    if len(knee):
        rho_star = float(knee.rho.min())
        x = np.maximum(0, ok.rho - rho_star).to_numpy()
        y = (ok.ratio - 1).to_numpy()
        kappa = float((x @ y) / max(1e-9, x @ x)) if x.any() else 0.0
        out.update(cliff="slowdown", rho_star=rho_star, kappa=kappa)
    else:
        out.update(cliff="none_in_slowdown", rho_star=None, kappa=0.0)
    out["fail_rho"] = float(t[t.failed].rho.min()) if t.failed.any() else None
    out["max_ratio"] = float(ok.ratio.max()) if len(ok) else None
    return out


if __name__ == "__main__":
    dirs = sorted(set(sum((glob.glob(os.path.join(ROOT, "results", "raw", p)) for p in sys.argv[1:]), [])))
    t = build(dirs)
    pd.set_option("display.width", 200)
    print(t.round(2).to_string(index=False))
    f = fit(t)
    json.dump(f, open(os.path.join(ROOT, "results", "overcommit_fit.json"), "w"), indent=1)
    print(json.dumps(f, indent=1))
