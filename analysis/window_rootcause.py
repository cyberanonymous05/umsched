"""Summarize exp09b (Amendment 16): does unmasking the attention-sink slots remove the rotating-window artifact?

Pairs every window of exp09b (stock and sink-safe rotating cache) with the same window of exp09 (full cache, truncation, sink control),
and reports per model the mean excess NLL over the sink control with a 95% t interval over windows, plus the share of the stock
artifact that the fix removes. Writes results/exp09b_summary.csv.
"""
from __future__ import annotations

import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
NAME = {"router": "Qwen3-0.6B", "extractor": "Llama-3.2-1B", "summarizer": "Qwen3-1.7B", "reasoner": "Qwen3-4B"}


def boot(x, n=10000, seed=0):
    """95% t interval over windows (the paper's interval method since the third version; name kept for the call sites)."""
    from scipy import stats as _st
    x = np.asarray(x, float)
    h = _st.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return float(x.mean() - h), float(x.mean() + h)


def main() -> None:
    a = pd.read_csv(os.path.join(ROOT, "results", "exp09_window_anomaly.csv")).pivot_table(index=["model", "window_idx"], columns="cond", values="nll")
    b = pd.read_csv(os.path.join(ROOT, "results", "exp09b_window_rootcause.csv")).pivot_table(index=["model", "window_idx"], columns="cond", values="nll")
    d = a.join(b, rsuffix="_rerun")
    gp = os.path.join(ROOT, "results", "exp09c_window_gap.csv")       # Amendment 17: same tokens as the sink control, original positions
    if os.path.exists(gp):
        d = d.join(pd.read_csv(gp).pivot_table(index=["model", "window_idx"], columns="cond", values="nll"))
    rows = []
    for m, g in d.groupby(level=0):
        stock, fixed = g["window"] - g["sink"], g["window_fixed"] - g["sink"]
        r = dict(model=m, name=NAME[m], n_windows=len(g), rerun_max_abs_diff=float((g["window_rerun"] - g["window"]).abs().max()),
                 stock_excess=float(stock.mean()), stock_lo=boot(stock)[0], stock_hi=boot(stock)[1],
                 fixed_excess=float(fixed.mean()), fixed_lo=boot(fixed)[0], fixed_hi=boot(fixed)[1],
                 fixed_vs_full=float((g["window_fixed"] - g["full"]).mean()))
        r["share_removed"] = 1 - r["fixed_excess"] / r["stock_excess"] if r["stock_excess"] > 0.1 else float("nan")
        if "gap" in g:
            gap = g["gap"] - g["sink"]
            r.update(gap_excess=float(gap.mean()), gap_lo=boot(gap)[0], gap_hi=boot(gap)[1],
                     fixed_minus_gap=float((g["window_fixed"] - g["gap"]).mean()),
                     fixed_minus_gap_lo=boot(g["window_fixed"] - g["gap"])[0], fixed_minus_gap_hi=boot(g["window_fixed"] - g["gap"])[1])
            print(f"{NAME[m]:13s} gap control (original positions) excess over sink {r['gap_excess']:+.3f} [{r['gap_lo']:+.3f}, {r['gap_hi']:+.3f}]; "
                  f"fixed window minus gap {r['fixed_minus_gap']:+.3f} [{r['fixed_minus_gap_lo']:+.3f}, {r['fixed_minus_gap_hi']:+.3f}]")
        r["R2_within_0.05"] = abs(r["fixed_excess"]) <= 0.05
        rows.append(r)
        print(f"{NAME[m]:13s} stock excess over sink {r['stock_excess']:+.3f} [{r['stock_lo']:+.3f}, {r['stock_hi']:+.3f}] -> fixed {r['fixed_excess']:+.3f} "
              f"[{r['fixed_lo']:+.3f}, {r['fixed_hi']:+.3f}]; removed {100 * r['share_removed']:.0f}%; fixed vs full {r['fixed_vs_full']:+.3f}; "
              f"rerun reproduces stock to {r['rerun_max_abs_diff']:.4f}")
    pd.DataFrame(rows).to_csv(os.path.join(ROOT, "results", "exp09b_summary.csv"), index=False)
    op = os.path.join(ROOT, "results", "exp09d_window_onetoken.csv")       # Amendment 17b: single-token prefill, Llama-3.2-1B
    if os.path.exists(op) and "gap" in d:
        o = pd.read_csv(op).set_index("window_idx")["nll"]
        g = d.loc["extractor"].loc[o.index]
        res = dict(windows=list(map(int, o.index)), max_abs_onetoken_minus_fixed=float((o - g["window_fixed"]).abs().max()),
                   mean_onetoken_minus_gap=float((o - g["gap"]).mean()), mean_fixed_minus_gap=float((g["window_fixed"] - g["gap"]).mean()))
        import json
        json.dump(res, open(os.path.join(ROOT, "results", "exp09d_summary.json"), "w"), indent=1)
        print(f"one-token prefill (Llama-3.2-1B, windows {res['windows']}): max |one-token - fixed| {res['max_abs_onetoken_minus_fixed']:.4f}; "
              f"one-token - gap {res['mean_onetoken_minus_gap']:+.3f} (fixed - gap on the same windows {res['mean_fixed_minus_gap']:+.3f})")
    print("-> results/exp09b_summary.csv")


if __name__ == "__main__":
    main()
