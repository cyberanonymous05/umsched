"""Compare the rotating-window experiments run on a SECOND PLATFORM (MLX 0.32.3 CUDA backend, Linux, RTX 3090) with the Apple M5 results.

PREREGISTRATION Amendment 20. Not a second Apple device. Inputs: Mac per-window NLL in results/exp09_window_anomaly.csv and
results/exp09b_window_rootcause.csv; second-platform copies in results/second_platform/. Writes results/second_platform/window_replication.json.
"""
from __future__ import annotations

import json
import os

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
R = os.path.join(ROOT, "results")
SP = os.path.join(R, "second_platform")
RNG = np.random.default_rng(20)
NAMES = {"router": "Qwen3-0.6B", "extractor": "Llama-3.2-1B", "summarizer": "Qwen3-1.7B", "reasoner": "Qwen3-4B"}


def wide(path_a: str, path_b: str) -> pd.DataFrame:
    a, b = pd.read_csv(path_a), pd.read_csv(path_b)
    a = a.pivot_table(index=["model", "window_idx"], columns="cond", values="nll")
    b = b.pivot_table(index=["model", "window_idx"], columns="cond", values="nll")[["window_fixed"]]
    return a.join(b, how="inner").reset_index()


def boot_mean(x: np.ndarray, B: int = 4000) -> tuple[float, float]:
    m = np.array([RNG.choice(x, len(x)).mean() for _ in range(B)])
    return float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))


def summarize(d: pd.DataFrame) -> dict:
    out = {}
    for m, g in d.groupby("model"):
        ex = (g.window - g["sink"]).to_numpy()
        fx = (g.window_fixed - g["sink"]).to_numpy()
        lo, hi = boot_mean(ex)
        out[m] = dict(n=int(len(g)), full=float(g.full.mean()), window=float(g.window.mean()), window_fixed=float(g.window_fixed.mean()), sink=float(g["sink"].mean()),
                      stock_excess=float(ex.mean()), stock_excess_ci=[lo, hi], fixed_excess=float(fx.mean()),
                      share_removed=float(1 - fx.mean() / ex.mean()) if abs(ex.mean()) > 0.2 else None)
    return out


def main() -> None:
    mac = wide(os.path.join(R, "exp09_window_anomaly.csv"), os.path.join(R, "exp09b_window_rootcause.csv"))
    here = wide(os.path.join(SP, "exp09_window_anomaly.csv"), os.path.join(SP, "exp09b_window_rootcause.csv"))
    sm, sh = summarize(mac), summarize(here)
    res, ok = {}, {"P0": True, "R1": True, "R2": True}
    for m in NAMES:
        j = mac[mac.model == m].merge(here[here.model == m], on=["model", "window_idx"], suffixes=("_mac", "_here"))
        r = float(np.corrcoef(j.full_mac, j.full_here)[0, 1])
        d_full = float(j.full_here.mean() - j.full_mac.mean())
        d_win = sh[m]["window"] - sm[m]["window"]
        d_fix = sh[m]["window_fixed"] - sm[m]["window_fixed"]
        res[m] = dict(name=NAMES[m], windows=int(len(j)), full_corr=r, full_mean_diff=d_full, window_diff=d_win, window_fixed_diff=d_fix,
                      mac=sm[m], here=sh[m])
        ok["P0"] &= bool(r >= 0.99 and abs(d_full) <= 0.05)
        ok["R1"] &= bool(abs(d_win) <= 0.05)
        ok["R2"] &= bool(abs(d_fix) <= 0.05)
    ok["R3"] = bool(all(sh[m]["stock_excess"] > 0.05 for m in ("router", "extractor", "summarizer")) and abs(sh["reasoner"]["stock_excess"]) < 0.10)
    ok["R4"] = bool(all((sh[m]["share_removed"] or 0) >= 0.80 for m in ("router", "extractor")))
    out = dict(models=res, predictions=ok)
    json.dump(out, open(os.path.join(SP, "window_replication.json"), "w"), indent=1)
    print(f"{'model':13s} {'r(full)':>8s} {'dfull':>7s} | {'window Mac':>10s} {'here':>7s} | {'fixed Mac':>9s} {'here':>7s} | {'excess Mac':>10s} {'here [CI]':>26s} | removed Mac/here")
    for m, v in res.items():
        a, b = v["mac"], v["here"]
        rm = lambda x: "  n/a" if x["share_removed"] is None else f"{100*x['share_removed']:4.0f}%"
        print(f"{v['name']:13s} {v['full_corr']:8.4f} {v['full_mean_diff']:+7.3f} | {a['window']:10.3f} {b['window']:7.3f} | {a['window_fixed']:9.3f} {b['window_fixed']:7.3f} | "
              f"{a['stock_excess']:+10.3f} {b['stock_excess']:+7.3f} [{b['stock_excess_ci'][0]:+.3f},{b['stock_excess_ci'][1]:+.3f}] | {rm(a)} / {rm(b)}")
    print("predictions:", ok)


if __name__ == "__main__":
    main()
