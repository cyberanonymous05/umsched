"""Calibrate and validate the simulator's wired-memory model against hardware cells (PREREGISTRATION Amendment 19b).

Hardware statistic (results/pooled_shielding.csv): per request, the maximum of the 4 Hz wired samples within [first token - 0.25 s,
last token + 0.25 s]; per cell, the maximum over completed 16-bit full-cache requests. The simulator statistic replicates that definition.
One scalar s multiplies the EXECUTING component of the wired model and is fitted ONLY on unmanaged cells at load 1.0, ballast 4 (seeds 11-15).
Validation sets V1-V3 are never used for fitting. CPU only; needs results/data/azure (public Azure LLM traces) and results/pooled_shielding.csv.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from umsched import wired_model  # noqa: E402
from umsched.policies import POLICIES  # noqa: E402
from umsched.sim import SimParams, simulate  # noqa: E402
from umsched.workload import make_trace_azure  # noqa: E402

KEYS = ["router", "extractor", "summarizer", "reasoner"]
CAP_OFFSET = 12.24
SIM_POLICIES = {"unmanaged", "edf_cap2", "pressure_aware", "pressure_aware_tuned", "static_partition", "window4096", "load_on_demand"}
RATE = {1.0: 0.6, 1.5: 0.9}
HZ = 4.0


def hardware_cells() -> pd.DataFrame:
    d = pd.read_csv(os.path.join(ROOT, "results", "pooled_shielding.csv"))
    d = d[d.run.isin(["exp03_heldout_hw", "exp03_heldout_hw_b5", "exp03_heldout_hw_fixwin"])].copy()
    m = d.cell.str.extract(r"^b(?P<b>[\d.]+)_l(?P<load>[\d.]+)_s(?P<seed>\d+)_(?P<pol>.+)$")
    d = pd.concat([d, m], axis=1)
    d["b"], d["load"], d["seed"] = d.b.astype(float), d.load.astype(float), d.seed.astype(int)
    h = d.groupby(["run", "pol", "b", "load", "seed"]).agg(hw=("wired_max_gib", "max"), n=("dec_ratio", "size")).reset_index()
    # the original window4096 / static_partition cells are superseded by the fixed-window re-run
    superseded = h[(h.run == "exp03_heldout_hw") & h.pol.isin(["window4096", "static_partition"])].index
    return h.drop(superseded)[lambda x: x.pol.isin(SIM_POLICIES)].reset_index(drop=True)


def sim_cell(policy: str, ballast: float, load: float, seed: int, dur: float = 120.0):
    """Run the simulator once with the wired model at scale 1 and return (sample times, executing component E(t), request windows)."""
    tr = make_trace_azure("conv", RATE[load], dur, seed)
    params = SimParams(capacity_gib=CAP_OFFSET - ballast, wired_crash_gib=99.0, ballast_gib=0.0, panic=True, kvq_overhead=1.15)
    res, tl = simulate(tr, POLICIES[policy](), KEYS, params, horizon_s=dur * 8 + 120)
    ser = np.array(tl.wired_series)                        # ballast 0 here, so column 1 = base + executing
    t, e = ser[:, 0], ser[:, 1] - wired_model.BASE_WIRED_GIB
    grid = np.arange(0.0, t[-1] + 1e-9, 1.0 / HZ)
    idx = np.clip(np.searchsorted(t, grid), 0, len(t) - 1)
    st, se = t[idx], e[idx]
    wins = [(r["tok_t"][0] - 1 / HZ, r["tok_t"][-1] + 1 / HZ) for r in res
            if not r["error"] and len(r["tok_t"]) >= 3 and not r["kv_bits"] and not r["max_kv_size"]]
    return st, se, wins


def stat(st, se, wins, ballast: float, s: float) -> float:
    best = -np.inf
    for a, b in wins:
        m = (st >= a) & (st <= b)
        v = se[m].max() if m.any() else se[np.argmin(np.abs(st - (a + b) / 2))]
        best = max(best, v)
    return ballast + wired_model.BASE_WIRED_GIB + s * best if np.isfinite(best) else np.nan


def evaluate(h: pd.DataFrame, cache: dict, s: float) -> pd.DataFrame:
    rows = []
    for r in h.itertuples():
        st, se, wins = cache[(r.pol, r.b, r.load, r.seed)]
        sim = stat(st, se, wins, r.b, s)
        rows.append(dict(run=r.run, pol=r.pol, b=r.b, load=r.load, seed=r.seed, hw=r.hw, sim=sim, err=sim - r.hw))
    return pd.DataFrame(rows).dropna(subset=["err"])


def summarize(d: pd.DataFrame) -> dict:
    return dict(cells=int(len(d)), mean_signed_error=round(float(d.err.mean()), 3), mean_abs_error=round(float(d.err.abs().mean()), 3),
                max_abs_error=round(float(d.err.abs().max()), 3),
                passes=bool(abs(d.err.mean()) <= 0.5 and d.err.abs().mean() <= 0.75))


def main() -> None:
    h = hardware_cells()
    print(f"{len(h)} hardware cells; policies {sorted(h.pol.unique())}")
    cache = {}
    for r in h.itertuples():
        key = (r.pol, r.b, r.load, r.seed)
        if key not in cache:
            cache[key] = sim_cell(*key)
    fit = h[(h.pol == "unmanaged") & (h.load == 1.0) & (h.b == 4.0)]
    grid = np.round(np.arange(0.30, 1.2001, 0.01), 2)
    errs = [evaluate(fit, cache, s).err.mean() for s in grid]
    s_fit = float(grid[int(np.argmin(np.abs(errs)))])
    print(f"fitted s = {s_fit} (mean signed error on the {len(fit)} fitting cells: {min(errs, key=abs):+.3f} GiB)")
    base1 = summarize(evaluate(fit, cache, 1.0))
    out = dict(s_fit=s_fit, fit_cells=int(len(fit)), uncalibrated_on_fit_cells=base1)
    v1 = h[(h.pol == "unmanaged") & (h.load == 1.5) & (h.b == 4.0)]
    v2 = h[(h.b == 5.0)]
    v3 = h[(h.b == 4.0) & ~((h.pol == "unmanaged") & (h.load == 1.0))]
    for name, sub in (("V1_unmanaged_load1.5", v1), ("V2_ballast5_admission_policies", v2), ("V3_all_other_ballast4", v3[~v3.index.isin(v1.index)])):
        ev = evaluate(sub, cache, s_fit)
        out[name] = summarize(ev)
        out[name]["uncalibrated_s1"] = summarize(evaluate(sub, cache, 1.0))
        out[name]["by_policy"] = {p: round(float(g.err.mean()), 3) for p, g in ev.groupby("pol")}
        ev.assign(set=name).to_csv(os.path.join(ROOT, "results", f"wired_sim_validation_{name.split('_')[0]}.csv"), index=False)
    out["all_validation_sets_pass"] = bool(all(out[k]["passes"] for k in ("V1_unmanaged_load1.5", "V2_ballast5_admission_policies", "V3_all_other_ballast4")))
    json.dump(out, open(os.path.join(ROOT, "results", "wired_sim_calibration.json"), "w"), indent=1)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
