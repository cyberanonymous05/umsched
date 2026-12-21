"""Amendment 57: matched rerun of the corrected controller and the unmanaged stack at 4 GiB on one OS build (macOS 27.3).
Reads RAW/exp03_heldout_hw_matched (20 cells). Per seed, loads averaged; paired difference corrected minus unmanaged; 95% t interval
over seeds; exact Wilcoxon signed-rank test; decode-aware SLO; requests shed; peak system wired memory per cell; decision reconstruction
(controller_accounting_check.run). Checks predictions M1-M6. Writes results/matched_rerun_summary.json and matched_rerun_cells.csv.
Usage: python3 analysis/matched_rerun_summary.py RAW_DIR"""
import glob, json, os, sys
import numpy as np, pandas as pd
from scipy import stats
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "analysis"))
from revision_policy_extras import cell  # noqa: E402
from controller_accounting_check import run as reconstruct  # noqa: E402
G = 2**30
RAW = sys.argv[1] if len(sys.argv) > 1 else os.path.join(ROOT, "results", "raw")
D = os.path.join(RAW, "exp03_heldout_hw_matched")
rows = []
for p in sorted(glob.glob(os.path.join(D, "b4_*", ""))):
    p = p.rstrip("/")
    if not os.path.exists(os.path.join(p, "results.json")):
        continue
    m = json.load(open(os.path.join(p, "meta.json"))); r = cell(p)
    h = pd.read_csv(os.path.join(p, "host.csv"))
    r.update(policy=m["policy"], seed=m["seed"], load=m["load"], aborted=bool(m.get("aborted")), reason=m.get("abort_reason", ""),
             peak_wired_gib=float(h.wired.max() / G), platform=m.get("env", {}).get("platform", ""),
             pressure_readable=bool((h.pressure >= 0).mean() > 0.99) if "pressure" in h else None)
    rows.append(r)
df = pd.DataFrame(rows); df.to_csv(os.path.join(ROOT, "results", "matched_rerun_cells.csv"), index=False)
out = dict(cells=len(df), platforms=sorted(set(df.platform)) if len(df) else [], aborted=df[df.aborted][["policy", "seed", "load", "reason"]].to_dict("records") if len(df) else [])
bad_seeds = set(df[df.aborted].seed) if len(df) else set()
def per_seed(pol):
    d = df[(df.policy == pol) & (~df.seed.isin(bad_seeds))]
    g = d.groupby("seed").agg(slo_offered=("slo_offered", "mean"), slo_decode=("slo_decode", "mean"), shed=("shed", "sum"), n=("load", "count"))
    return g[g.n == 2]
def ci(x):
    x = np.asarray(x, float); n = len(x); se = x.std(ddof=1) / np.sqrt(n); t = stats.t.ppf(.975, n - 1)
    w = stats.wilcoxon(x, alternative="two-sided", method="exact").pvalue if n >= 2 and np.any(x != 0) else float("nan")
    return dict(mean=float(x.mean()), lo=float(x.mean() - t * se), hi=float(x.mean() + t * se), below=int((x < 0).sum()), n=n, wilcoxon_p=float(w))
if len(df):
    u, c = per_seed("unmanaged"), per_seed("pa_corrected"); seeds = sorted(set(u.index) & set(c.index)); out["seeds"] = [int(s) for s in seeds]
    if len(seeds) >= 3:
        out["levels"] = dict(unmanaged=float(u.slo_offered.loc[seeds].mean()), corrected=float(c.slo_offered.loc[seeds].mean()),
                             unmanaged_decode=float(u.slo_decode.loc[seeds].mean()), corrected_decode=float(c.slo_decode.loc[seeds].mean()))
        out["ttft_corrected_minus_unmanaged"] = ci(c.slo_offered.loc[seeds] - u.slo_offered.loc[seeds])
        out["decode_corrected_minus_unmanaged"] = ci(c.slo_decode.loc[seeds] - u.slo_decode.loc[seeds])
        out["shed_corrected"] = int(c.shed.loc[seeds].sum()); out["shed_unmanaged"] = int(u.shed.loc[seeds].sum())
        t = out["ttft_corrected_minus_unmanaged"]; dd = out["decode_corrected_minus_unmanaged"]
        out["M1"] = bool(t["mean"] < 0 and t["below"] >= 4); out["M2"] = bool(t["hi"] < 0); out["M3"] = bool(dd["lo"] <= 0 <= dd["hi"])
        out["M4"] = bool(out["shed_corrected"] <= 10)
    tot, _ = reconstruct(os.path.join(D, "b4_*_pa_corrected"), "corr"); out["reconstruction"] = tot
    out["M5"] = bool(tot["samples"] > 0 and tot["kcap"] / tot["samples"] >= 0.9) if tot["samples"] else None
    out["peak_wired_max_gib"] = float(df.peak_wired_gib.max()); out["M6"] = bool(out["peak_wired_max_gib"] <= 13.5 and not len(out["aborted"]))
    out["pressure_readable_all_cells"] = bool(df.pressure_readable.all())
json.dump(out, open(os.path.join(ROOT, "results", "matched_rerun_summary.json"), "w"), indent=1, default=float); print(json.dumps(out, indent=1, default=float))
