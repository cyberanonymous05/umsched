"""Amendment 25: compare the simulator's concurrency with the hardware's, cell by cell, and relate it to the wired-memory error. CPU only."""
import json, os, sys
import numpy as np
import pandas as pd
from scipy import stats
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "analysis"))
import validate_wired_sim as v
from umsched.policies import POLICIES
from umsched.sim import SimParams, simulate
from umsched.workload import make_trace_azure


def sim_conc(policy, ballast, load, seed, dur=120.0):
    tr = make_trace_azure("conv", v.RATE[load], dur, seed)
    params = SimParams(capacity_gib=v.CAP_OFFSET - ballast, wired_crash_gib=99.0, panic=True, kvq_overhead=1.15)
    res, _ = simulate(tr, POLICIES[policy](), v.KEYS, params, horizon_s=dur * 8 + 120)
    ivs = [(r["t_start"], r["t_end"]) for r in res if not r["error"] and r.get("t_start") and r.get("t_end")]
    out = []
    for r in res:
        tt = r.get("tok_t") or []
        if r["error"] or len(tt) < 3 or r["kv_bits"] or r["max_kv_size"]:
            continue
        d0, d1 = tt[0], tt[-1]; win = max(1e-6, d1 - d0)
        conc = sum(max(0.0, min(e, d1) - max(s, d0)) for s, e in ivs) / win - 1.0
        out.append(max(0.0, conc))
    return float(np.mean(out)) if out else np.nan


def main():
    h = v.hardware_cells()
    d = pd.read_csv(os.path.join(ROOT, "results", "pooled_shielding.csv"))
    d = d[d.run.isin(["exp03_heldout_hw", "exp03_heldout_hw_b5", "exp03_heldout_hw_fixwin"])].copy()
    m = d.cell.str.extract(r"^b(?P<b>[\d.]+)_l(?P<load>[\d.]+)_s(?P<seed>\d+)_(?P<pol>.+)$")
    d = pd.concat([d, m], axis=1); d["b"], d["load"], d["seed"] = d.b.astype(float), d.load.astype(float), d.seed.astype(int)
    hw = d.groupby(["run", "pol", "b", "load", "seed"]).concurrency.mean().rename("hw_conc").reset_index()
    t = h.merge(hw, on=["run", "pol", "b", "load", "seed"])
    t["sim_conc"] = [sim_conc(r.pol, r.b, r.load, r.seed) for r in t.itertuples()]
    t["diff"] = t.sim_conc - t.hw_conc
    err = pd.concat([pd.read_csv(os.path.join(ROOT, "results", f"wired_sim_validation_V{i}.csv")) for i in (1, 2, 3)])
    t = t.merge(err[["pol", "b", "load", "seed", "err"]], on=["pol", "b", "load", "seed"], how="left")
    print(t.groupby("pol").agg(n=("diff", "size"), hw=("hw_conc", "mean"), sim=("sim_conc", "mean"), mean_diff=("diff", "mean"), frac_sim_below=("diff", lambda x: float((x < 0).mean()))).round(3).to_string())
    e = t[t.pol == "edf_cap2"]; u = t[t.pol == "unmanaged"]
    ok = t.dropna(subset=["err", "diff"])
    rho = stats.spearmanr(ok["diff"], ok.err)
    out = dict(per_policy=t.groupby("pol").agg(n=("diff", "size"), hw=("hw_conc", "mean"), sim=("sim_conc", "mean"), mean_diff=("diff", "mean")).round(3).reset_index().to_dict("records"),
               X1=dict(frac_sim_below=float((e["diff"] < 0).mean()), n=int(len(e)), passes=bool((e["diff"] < 0).mean() >= 0.7)),
               X2=dict(mean_diff=float(u["diff"].mean()), passes=bool(abs(u["diff"].mean()) <= 0.15)),
               X3=dict(spearman=float(rho.statistic), p=float(rho.pvalue), n=int(len(ok)), passes=bool(rho.statistic > 0.3)))
    json.dump(out, open(os.path.join(ROOT, "results", "sim_vs_hw_concurrency.json"), "w"), indent=1)
    print({k: out[k] for k in ("X1", "X2", "X3")})


if __name__ == "__main__":
    main()
