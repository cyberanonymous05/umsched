"""Aggregate exp04 CSVs into per-model/config dNLL with 95% t intervals over windows (paired by window)."""
from __future__ import annotations

import glob
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "analysis"))
from stats import t_ci as boot_ci  # noqa: E402  (t interval over windows; name kept for the call sites)


def load(pattern: str) -> pd.DataFrame:
    fs = sorted(glob.glob(os.path.join(ROOT, "results", "raw", pattern)))
    return pd.concat([pd.read_csv(f).assign(src=os.path.basename(f)) for f in fs], ignore_index=True) if fs else pd.DataFrame()


def table() -> pd.DataFrame:
    prec = load("exp04_suite_prec_*.csv")
    win = load("exp04_suite_win*.csv")
    fix = load("exp04_suitefix_win*_extractor_*.csv")              # rerun after the max_kv_size fix (Llama extractor)
    if len(fix):
        win = pd.concat([win[win.model != "extractor"], fix], ignore_index=True)
    rows = []
    if len(prec):
        for (m, ctx), g in prec.groupby(["model", "ctx"]):
            base = g[g.bits == 16].set_index("window").nll
            for bits in (8, 4):
                x = g[g.bits == bits].set_index("window").nll
                d = (x - base).dropna().to_numpy()
                lo, hi = boot_ci(d)
                rows.append(dict(model=m, ctx=ctx, config=f"kv{bits}bit", n=len(d), dnll=d.mean(), lo=lo, hi=hi,
                                 passes_bound=bool(hi <= 0.05)))
    if len(win):
        for (m, ctx, mk), g in win.groupby(["model", "ctx", "max_kv"]):
            full = prec[(prec.model == m) & (prec.ctx == ctx) & (prec.bits == 16)].set_index("window").nll if len(prec) else None
            if full is None or full.empty:
                continue
            d = (g.set_index("window").nll - full).dropna().to_numpy()
            lo, hi = boot_ci(d)
            rows.append(dict(model=m, ctx=ctx, config=f"window{int(mk)}", n=len(d), dnll=d.mean(), lo=lo, hi=hi,
                             passes_bound=bool(hi <= 0.05)))
    return pd.DataFrame(rows)


if __name__ == "__main__":
    t = table()
    pd.set_option("display.width", 200)
    print(t.round(3).to_string(index=False))
    out = os.path.join(ROOT, "results", "quality_table.csv")
    t.to_csv(out, index=False)
    print("->", out)
