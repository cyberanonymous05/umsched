"""Build the corrected held-out table: original cells, with window4096/static_partition replaced by the fixed-cache reruns.

Output: results/raw/exp03_heldout_hw_merged/cells.csv (+ a note file). Originals are untouched.
"""
from __future__ import annotations

import os
import sys

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SUPERSEDED = {"window4096", "static_partition"}


def main() -> None:
    a = pd.read_csv(os.path.join(ROOT, "results", "raw", "exp03_heldout_hw", "cells.csv"))
    fx_path = os.path.join(ROOT, "results", "raw", "exp03_heldout_hw_fixwin", "cells.csv")
    if not os.path.exists(fx_path):
        print("fixwin cells.csv missing; nothing to merge")
        return
    b = pd.read_csv(fx_path)
    keep = a[~a.policy.isin(SUPERSEDED)]
    merged = pd.concat([keep, b[b.policy.isin(SUPERSEDED)]], ignore_index=True)
    out = os.path.join(ROOT, "results", "raw", "exp03_heldout_hw_merged")
    os.makedirs(out, exist_ok=True)
    merged.to_csv(os.path.join(out, "cells.csv"), index=False)
    open(os.path.join(out, "NOTE.txt"), "w").write(
        "Original exp03_heldout_hw cells, except window4096 and static_partition which come from exp03_heldout_hw_fixwin\n"
        "(max_kv_size was silently ignored for the Llama extractor in the originals; see results/findings_log.md F17).\n")
    print(merged.groupby(["load", "policy"]).size().unstack(0).to_string())
    print("->", out)


if __name__ == "__main__":
    main()
