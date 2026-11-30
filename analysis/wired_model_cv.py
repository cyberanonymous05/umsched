"""Leave-one-policy-out cross-validation of two structures for the simulator's wired-memory model (PREREGISTRATION Amendment 22). CPU only."""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "analysis"))
import validate_wired_sim as v  # noqa: E402
from umsched import wired_model  # noqa: E402
from umsched.policies import POLICIES  # noqa: E402
from umsched.sim import SimParams, simulate  # noqa: E402
from umsched.workload import make_trace_azure  # noqa: E402


def sim_cell_en(policy, ballast, load, seed, dur=120.0):
    tr = make_trace_azure("conv", v.RATE[load], dur, seed)
    params = SimParams(capacity_gib=v.CAP_OFFSET - ballast, wired_crash_gib=99.0, ballast_gib=0.0, panic=True, kvq_overhead=1.15)
    res, tl = simulate(tr, POLICIES[policy](), v.KEYS, params, horizon_s=dur * 8 + 120)
    ser = np.array(tl.wired_series); t, e = ser[:, 0], ser[:, 1] - wired_model.BASE_WIRED_GIB
    n = np.array([r[2] for r in tl], float)[: len(t)]
    grid = np.arange(0.0, t[-1] + 1e-9, 1.0 / v.HZ); idx = np.clip(np.searchsorted(t, grid), 0, len(t) - 1)
    wins = [(r["tok_t"][0] - 1 / v.HZ, r["tok_t"][-1] + 1 / v.HZ) for r in res
            if not r["error"] and len(r["tok_t"]) >= 3 and not r["kv_bits"] and not r["max_kv_size"]]
    return t[idx], e[idx], n[idx], wins


def stat(c, ballast, s, c0):
    st, e, n, wins = c
    x = s * e + c0 * n
    best = -np.inf
    for a, b in wins:
        m = (st >= a) & (st <= b)
        best = max(best, x[m].max() if m.any() else x[np.argmin(np.abs(st - (a + b) / 2))])
    return ballast + wired_model.BASE_WIRED_GIB + best if np.isfinite(best) else np.nan


def errors(cells, cache, s, c0):
    return np.array([stat(cache[(r.pol, r.b, r.load, r.seed)], r.b, s, c0) - r.hw for r in cells.itertuples()])


def fit(cells, cache, two):
    ok = ~np.isnan(errors(cells, cache, 1.0, 0.0))
    cells = cells[ok]
    if two:
        f = lambda p: float(np.mean(errors(cells, cache, p[0], p[1]) ** 2))
        r = minimize(f, [0.7, 0.1], method="L-BFGS-B", bounds=[(0.3, 1.3), (0.0, 1.5)])
        return float(r.x[0]), float(r.x[1])
    f = lambda p: float(np.mean(errors(cells, cache, p[0], 0.0) ** 2))
    return float(minimize(lambda p: f(p), [0.7], method="L-BFGS-B", bounds=[(0.3, 1.3)]).x[0]), 0.0


def main() -> None:
    h = v.hardware_cells()
    cache = {}
    for r in h.itertuples():
        k = (r.pol, r.b, r.load, r.seed)
        if k not in cache:
            cache[k] = sim_cell_en(*k)
    out = {"folds": {}}
    pooled = {"M1": [], "M2": []}
    for pol in sorted(h.pol.unique()):
        train, test = h[h.pol != pol], h[h.pol == pol]
        row = {}
        for name, two in (("M1", False), ("M2", True)):
            s, c0 = fit(train, cache, two)
            err = errors(test, cache, s, c0); err = err[~np.isnan(err)]
            pooled[name].append(err)
            row[name] = dict(s=s, c0=c0, n=int(len(err)), mean_signed=float(err.mean()), mean_abs=float(np.abs(err).mean()),
                             passes=bool(abs(err.mean()) <= 0.5 and np.abs(err).mean() <= 0.75))
        out["folds"][pol] = row
        print(f"held out {pol:22s} M1 s={row['M1']['s']:.2f}: signed {row['M1']['mean_signed']:+.2f} abs {row['M1']['mean_abs']:.2f} {'PASS' if row['M1']['passes'] else 'fail'} | "
              f"M2 s={row['M2']['s']:.2f} c0={row['M2']['c0']:.2f}: signed {row['M2']['mean_signed']:+.2f} abs {row['M2']['mean_abs']:.2f} {'PASS' if row['M2']['passes'] else 'fail'}")
    for name in pooled:
        e = np.concatenate(pooled[name])
        out[f"pooled_{name}"] = dict(n=int(len(e)), mean_signed=float(e.mean()), mean_abs=float(np.abs(e).mean()), passes=bool(abs(e.mean()) <= 0.5 and np.abs(e).mean() <= 0.75))
        print(f"POOLED held-out {name}: n={len(e)} signed {e.mean():+.3f} abs {np.abs(e).mean():.3f} -> {'PASS' if out[f'pooled_{name}']['passes'] else 'fail'}")
    f = out["folds"]
    out["predictions"] = dict(C1=bool(out["pooled_M2"]["mean_abs"] < out["pooled_M1"]["mean_abs"]),
                              C2=bool(f["edf_cap2"]["M1"]["mean_signed"] < -0.5 and f["edf_cap2"]["M2"]["passes"]),
                              C3=bool(all(0 < v_["M2"]["c0"] < 1 for v_ in f.values())))
    json.dump(out, open(os.path.join(ROOT, "results", "wired_model_cv.json"), "w"), indent=1)
    print("predictions:", out["predictions"])


if __name__ == "__main__":
    main()
