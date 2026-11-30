"""Compare the two device-emulation modes (wired vs swappable ballast) at identical levels.

If the stack's latency and the host's reclaim behaviour agree, the wired-ballast emulation used throughout the paper is not
driving the conclusions; if they differ, the size of the difference bounds how much the emulation inflates the effect.
"""
from __future__ import annotations

import glob
import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "analysis"))
from summarize import load_cells  # noqa: E402

if __name__ == "__main__":
    frames = []
    for mode in ("wired", "swappable"):
        for d in sorted(glob.glob(os.path.join(ROOT, "results", "raw", f"exp01_validity_{mode}_*"))):
            f = load_cells(d)
            f["mode"] = mode
            frames.append(f)
    if not frames:
        print("no validity runs yet; run scripts/run_ballast_validity.sh on an idle, plugged-in machine")
        raise SystemExit(0)
    df = pd.concat(frames, ignore_index=True)
    ok = df[df.error.fillna("").astype(str).str.len() == 0]
    g = ok.groupby(["mode", "ballast_gib", "ctx"]).agg(n=("rid", "count"), ttft_s=("ttft_ms", lambda x: x.mean() / 1e3),
                                                       dec_ms=("dec_ms_mean", "mean"), swap_gib=("swap_max_gib", "max"),
                                                       avail_min=("avail_min_gib", "min")).round(3)
    pd.set_option("display.width", 200)
    print(g.to_string())
    piv = g.reset_index().pivot_table(index=["ballast_gib", "ctx"], columns="mode", values=["ttft_s", "dec_ms"])
    if ("ttft_s", "wired") in piv and ("ttft_s", "swappable") in piv:
        piv[("ratio", "ttft")] = piv[("ttft_s", "swappable")] / piv[("ttft_s", "wired")]
        piv[("ratio", "dec")] = piv[("dec_ms", "swappable")] / piv[("dec_ms", "wired")]
        print("\nswappable / wired ratios (1.0 = emulation mode does not matter):")
        print(piv.round(3).to_string())
    err = df[df.error.fillna("").astype(str).str.len() > 0]
    print(f"\nfailed/aborted cells: {len(err)}")
    df.to_csv(os.path.join(ROOT, "results", "ballast_validity.csv"), index=False)
