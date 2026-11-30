"""Collapse raw exp01 cell directories into one tidy CSV row per request."""
from __future__ import annotations

import csv
import glob
import json
import os
import sys

import numpy as np
import pandas as pd

GIB = 2**30


def load_cells(run_dir: str) -> pd.DataFrame:
    rows = []
    for cell in sorted(glob.glob(os.path.join(run_dir, "*"))):
        mp, rp, hp = (os.path.join(cell, f) for f in ("meta.json", "results.json", "host.csv"))
        if not os.path.exists(mp):
            continue
        meta = json.load(open(mp))
        res = json.load(open(rp)) if os.path.exists(rp) else []
        host = pd.read_csv(hp) if os.path.exists(hp) and os.path.getsize(hp) > 0 else pd.DataFrame()
        hs = {}
        if len(host):
            hs = dict(
                swapouts=int(host.swapouts.iloc[-1] - host.swapouts.iloc[0]),
                swapins=int(host.swapins.iloc[-1] - host.swapins.iloc[0]),
                pageouts=int(host.pageouts.iloc[-1] - host.pageouts.iloc[0]),
                compress=int(host.compressions.iloc[-1] - host.compressions.iloc[0]),
                decompress=int(host.decompressions.iloc[-1] - host.decompressions.iloc[0]),
                swap_max_gib=host.swap_used.max() / GIB,
                avail_min_gib=host.avail.min() / GIB,
                pressure_max=int(host.pressure.max()),
            )
        base = dict(cell=meta["cell"], ballast_gib=meta["ballast_gib"], ctx=meta["ctx"],
                    kv_bits=meta.get("kv_bits"), aborted=meta.get("aborted"),
                    abort_reason=meta.get("abort_reason"),
                    avail_after_load_gib=meta.get("avail_after_load", 0) / GIB,
                    load_ok=meta.get("load_ok"), **hs)
        if not res:
            rows.append({**base, "rid": -1, "error": meta.get("abort_reason") or meta.get("cell_error") or "no_result"})
        for r in res:
            tt = np.array(r["tok_t"])
            gaps = 1e3 * np.diff(tt) if len(tt) > 1 else np.array([np.nan])
            rows.append({**base, "rid": r["rid"], "model": r["model"], "error": r["error"],
                         "ttft_ms": 1e3 * (r["t_first"] - r["t_arrival"]) if r["t_first"] else np.nan,
                         "dec_ms_mean": float(np.nanmean(gaps)), "dec_ms_p95": float(np.nanpercentile(gaps, 95)),
                         "dec_ms_max": float(np.nanmax(gaps)), "n_tok": len(tt),
                         "peak_gb": r["peak_gb"], "rss_gb": r["rss_gb"], "cache_gb": r["cache_gb"],
                         "prompt_tps": r["prompt_tps"], "gen_tps": r["gen_tps"]})
    return pd.DataFrame(rows)


if __name__ == "__main__":
    df = load_cells(sys.argv[1])
    out = os.path.join(sys.argv[1], "summary.csv")
    df.to_csv(out, index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    cols = [c for c in ["cell", "rid", "ttft_ms", "dec_ms_mean", "dec_ms_p95", "dec_ms_max", "swapouts",
                        "compress", "avail_min_gib", "peak_gb", "error", "aborted"] if c in df.columns]
    print(df[cols].round(2).to_string(index=False))
    print("->", out)
