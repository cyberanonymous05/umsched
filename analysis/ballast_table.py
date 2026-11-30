"""Policy SLO differences to the unmanaged stack at 0.6 requests/s in the three sweeps, each within its own OS build (no cross-build subtraction). Writes results/ballast_table.json and prints the LaTeX rows of Table tab:ballast."""
import json, os
import numpy as np, pandas as pd
from scipy import stats
R = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results")
S = {"wired4_oct": pd.read_csv(f"{R}/revision_policy_extras_cells.csv"), "wired5_nov": pd.read_csv(f"{R}/b5all_cells.csv"), "swap6_nov": pd.read_csv(f"{R}/swapballast_cells.csv")}
names = [("unmanaged", "Unmanaged (level)"), ("edf_cap2", "EDF, cap 2"), ("load_on_demand", "Eviction"), ("pressure_aware", "Controller, default"), ("pressure_aware_tuned", "Controller, frozen"), ("fixedkv8", "KV 8-bit"), ("window4096", "Window"), ("static_partition", "Static partition")]
out = {}
for s, d in S.items():
    if "load" in d: d = d[d.load == 1.0]
    if "aborted" in d: d = d[~d.aborted]
    u = d[d.policy == "unmanaged"].set_index("seed").slo_offered
    for p, _ in names:
        g = d[d.policy == p].set_index("seed").slo_offered
        if p == "unmanaged": out[f"{s}|{p}"] = dict(level=float(g.mean()), n=len(g)); continue
        x = (g - u).dropna().to_numpy(); n = len(x); h = stats.t.ppf(.975, n - 1) * x.std(ddof=1) / np.sqrt(n)
        out[f"{s}|{p}"] = dict(diff=float(x.mean()), lo=float(x.mean() - h), hi=float(x.mean() + h), lower=int((x < 0).sum()), n=n)
json.dump(out, open(f"{R}/ballast_table.json", "w"), indent=1)
sg = lambda v: ("$+" if v >= 0 else "$-") + f"{abs(v):.3f}$"
for p, lab in names:
    c = []
    for s in S:
        o = out[f"{s}|{p}"]; c.append(f"{o['level']:.3f}" if "level" in o else f"{sg(o['diff'])} ({o['lower']}/{o['n']})")
    print(f"{lab} & " + " & ".join(c) + r"\\")
print({k: {a: round(b, 3) for a, b in v.items()} for k, v in out.items() if "wired4" in k})
