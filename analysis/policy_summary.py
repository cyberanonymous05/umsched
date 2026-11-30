"""Aggregate exp02/exp03 cells: SLO attainment, TTFT percentiles, goodput, memory-activity.

SLO attainment counts every *offered* request: errors, shed requests and requests that never
completed all count as violations, so a policy cannot win by dropping work.
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from umsched.policies import SLO_TTFT_S, slo_for  # noqa: E402
from umsched.worker import Request  # noqa: E402

GIB = 2**30


def cell_metrics(cell_dir: str) -> dict | None:
    mp = os.path.join(cell_dir, "meta.json")
    if not os.path.exists(mp):
        return None
    meta = json.load(open(mp))
    res = json.load(open(os.path.join(cell_dir, "results.json")))
    host = pd.read_csv(os.path.join(cell_dir, "host.csv"))
    n_off = meta.get("n_requests", len(res))
    if n_off == 0:
        n_off = max(1, len(res))
    ok = [r for r in res if not r["error"] and r["t_first"]]
    met = [r for r in ok if (r["t_first"] - r["t_arrival"]) <= slo_for(Request(rid=0, model=r["model"], n_prompt=r["n_prompt"], n_gen=0))]
    ttft = np.array([1e3 * (r["t_first"] - r["t_arrival"]) for r in ok]) if ok else np.array([np.nan])
    e2e = np.array([1e3 * (r["t_end"] - r["t_arrival"]) for r in ok]) if ok else np.array([np.nan])
    span = max(1e-6, max((r["t_end"] for r in res), default=0) - min((r["t_arrival"] for r in res), default=0))
    bits = [r.get("kv_bits") or 16 for r in ok]
    m = dict(
        cell=meta["cell"], policy=meta.get("policy", "unmanaged"), ballast=meta["ballast_gib"],
        load=meta.get("load", np.nan), seed=meta.get("seed", np.nan), offered=n_off, ok=len(ok),
        shed=sum(r["error"] == "shed" for r in res), errors=sum(bool(r["error"]) and r["error"] != "shed" for r in res),
        slo_attain=len(met) / max(1, n_off), ttft_p50=np.nanpercentile(ttft, 50), ttft_p95=np.nanpercentile(ttft, 95),
        e2e_p95=np.nanpercentile(e2e, 95), goodput_tps=sum(len(r["tok_t"]) for r in ok) / span,
        frac_quant=float(np.mean([b < 16 for b in bits])) if bits else 0.0,
        frac_truncated=float(np.mean([bool(r.get("max_kv_size")) for r in ok])) if ok else 0.0,
        aborted=bool(meta.get("aborted")), abort_reason=meta.get("abort_reason", ""),
        swapouts=int(host.swapouts.iloc[-1] - host.swapouts.iloc[0]),
        compress=int(host.compressions.iloc[-1] - host.compressions.iloc[0]),
        swap_max_gib=host.swap_used.max() / GIB, avail_min_gib=host.avail.min() / GIB,
        pressure_max=int(host.pressure.max()),
    )
    vp = os.path.join(cell_dir, "victim.csv")
    if os.path.exists(vp) and os.path.getsize(vp) > 0:
        v = pd.read_csv(vp)
        v = v[v.t > 5]
        if len(v):
            m["v_cold_p99_ms"] = float(v.cold_p99_us.quantile(0.95) / 1e3)      # p95 over seconds of per-second p99
            m["v_cold_max_ms"] = float(v.cold_max_us.max() / 1e3)
            m["v_cold_gt5ms"] = float(v.cold_gt5ms.sum() / max(1, v.n_cold.sum()))
            m["v_hot_p99_ms"] = float(v.hot_p99_us.quantile(0.95) / 1e3)
    pp, pl = os.path.join(cell_dir, "probe.csv"), os.path.join(cell_dir, "pulse.csv")
    if os.path.exists(pp) and os.path.exists(pl) and os.path.getsize(pp) > 0:
        pr, pu = pd.read_csv(pp), pd.read_csv(pl)
        def state_at(t):
            s_ = pu[pu.t <= t]
            return s_.state.iloc[-1] if len(s_) else "off"
        pr["state"] = [state_at(t) for t in pr.t]
        for st_ in ("on", "off"):
            x = pr[(pr.state == st_) & (pr.ok == 1)].wall_s.to_numpy()
            m[f"c_{st_}_n"] = len(x)
            m[f"c_{st_}_p50"] = float(np.percentile(x, 50)) if len(x) else np.nan
            m[f"c_{st_}_p95"] = float(np.percentile(x, 95)) if len(x) else np.nan
        m["c_fail"] = int((pr.ok == 0).sum())
        if "unix0" in meta:
            def arr_state(r):
                return state_at(meta["unix0"] + (r["t_arrival"] - meta["mono0"]))
            for st_ in ("on", "off"):
                reqs = [r for r in res if arr_state(r) == st_]
                good = [r for r in reqs if not r["error"] and r["t_first"] and
                        (r["t_first"] - r["t_arrival"]) <= slo_for(Request(rid=0, model=r["model"], n_prompt=r["n_prompt"], n_gen=0))]
                m[f"slo_{st_}"] = len(good) / len(reqs) if reqs else np.nan
    for mod in SLO_TTFT_S:
        t = [1e3 * (r["t_first"] - r["t_arrival"]) for r in ok if r["model"] == mod]
        m[f"ttft_p95_{mod}"] = np.percentile(t, 95) if t else np.nan
    return m


def boot_ci(x, n=2000, seed=0):
    x = np.asarray([v for v in x if np.isfinite(v)])
    if len(x) < 2:
        return (np.nan, np.nan)
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n, len(x))).mean(axis=1)
    return tuple(np.percentile(means, [2.5, 97.5]))


if __name__ == "__main__":
    run = sys.argv[1]
    rows = [m for c in sorted(glob.glob(os.path.join(run, "*"))) if (m := cell_metrics(c))]
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(run, "cells.csv"), index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    g = df.groupby(["ballast", "load", "policy"]).agg(
        n=("seed", "count"), slo=("slo_attain", "mean"), p95=("ttft_p95", "mean"),
        goodput=("goodput_tps", "mean"), quant=("frac_quant", "mean"), trunc=("frac_truncated", "mean"), shed=("shed", "sum"),
        err=("errors", "sum"), swapouts=("swapouts", "mean"), abort=("aborted", "sum")).round(3)
    print(g.to_string())
    print("->", os.path.join(run, "cells.csv"))
