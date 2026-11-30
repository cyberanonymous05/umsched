"""Post hoc checks of exp26 (Amendment 50; NOT predictions). (1) longest run of critical pressure, in any cell; (2) how often the controllers' extra margin would be active with swap-out only (the broken reader) and with the
repaired reader; (3) the browser effect on the unmanaged stack and its decode time, as in exp25; (4) the unmanaged cells of exp26 against the same cells of the earlier sessions; (5) power and thermal log. Writes results/exp26_posthoc.json."""
import glob, json, os, sys
import numpy as np, pandas as pd
from scipy import stats
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = os.path.join(ROOT, "results")
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "analysis"))
from exp26_summary import DEF, paired  # noqa: E402
out = {}


def longest(t, flag):
    """Longest time (s) between the first and the last sample of a run of consecutive flagged samples."""
    best = cur = 0.0; start = None
    for x, f in zip(t, flag):
        start = (x if start is None else start) if f else None
        cur = x - start if start is not None else 0.0; best = max(best, cur)
    return best


# (1), (2)
crit, marg = {}, {}
for ph, name in DEF.items():
    best, n, old, new, gap = 0.0, 0, 0, 0, 0.0
    for p in sorted(glob.glob(f"{R}/raw/{name}/*/host.csv")):
        h = pd.read_csv(p); best = max(best, longest(h.t.to_numpy(), (h.pressure >= 4).to_numpy())); gap = max(gap, float(h.t.diff().max()))
        so = (h.swapouts - h.swapouts.shift(8).fillna(h.swapouts.iloc[0])) > 0          # the runner compares the latest sample with the one eight samples earlier
        n += len(h); old += int(so.sum()); new += int((so | (h.pressure >= 2)).sum())
    crit[ph] = dict(longest_critical_s=best, longest_sample_gap_s=gap); marg[ph] = dict(samples=n, swapout_only=old / n, repaired=new / n)
out["critical"], out["margin_active"] = crit, marg

# (3)
d = pd.read_csv(f"{R}/exp26_cells.csv")


def dec(path):
    return [1e3 * (r["t_end"] - r["t_first"]) / (len(r["tok_t"]) - 1) for r in json.load(open(path + "results.json")) if not r["error"] and r["t_first"] and len(r["tok_t"]) >= 2]


g = lambda ph, pol="unmanaged": d[(d.phase == ph) & (d.policy == pol)].set_index("seed")
out["browser_unmanaged"] = {q: paired(g("Bon")[q], g("Boff")[q]) for q in ("slo_offered", "slo_decode", "e2e_p95")}
off, on, by = [], [], {}
for s in range(11, 16):
    a, b = dec(f"{R}/raw/exp26_browser_off/b0_l1_s{s}_unmanaged/"), dec(f"{R}/raw/exp26_browser_on/b0_l1_s{s}_unmanaged/"); off += a; on += b; by[s] = float(np.median(b) / np.median(a))
out["browser_unmanaged"]["decode_ratio_pooled"], out["browser_unmanaged"]["decode_ratio_by_seed"] = float(np.median(on) / np.median(off)), by
b = pd.read_csv(f"{R}/exp26_browser_mem.csv", names=["seed", "t", "browser_gib", "swap_gib"]); out["browser_gib"] = dict(median=float(b.browser_gib.median()), min=float(b.browser_gib.min()), max=float(b.browser_gib.max()))

# (4) same seeds, same load, same build, an earlier session; policy order and wired guard differ
old = {}
e25 = pd.read_csv(f"{R}/exp25_cells.csv"); sw = pd.read_csv(f"{R}/swapballast_cells.csv"); c0 = pd.read_csv(f"{R}/exp16_chains_cells.csv"); c6 = pd.read_csv(f"{R}/exp16_chainswap_cells.csv")
u = lambda x: x[x.policy == "unmanaged"].set_index("seed")
for ph, prev, q in (("A", u(c0), "chain_slo"), ("Boff", u(e25[e25.cond == "off"]), "slo_offered"), ("Bon", u(e25[e25.cond == "on"]), "slo_offered"), ("C", u(c6), "chain_slo"), ("D", u(sw), "slo_offered")):
    old[ph] = dict(metric=q, new=float(g(ph)[q].mean()), earlier=float(prev[q].mean()), **{"diff_" + k: v for k, v in paired(g(ph)[q], prev[q]).items()})
    old[ph]["e2e_p50"] = paired(g(ph)["e2e_p50"], prev["e2e_p50"])
out["unmanaged_vs_earlier_session"] = old

# (5)
pw = pd.read_csv(f"{R}/exp26_power.csv"); out["power"] = dict(samples=len(pw), thermal_levels={str(k): int(v) for k, v in pw.thermal_level.value_counts().items()}, ns_levels={str(k): int(v) for k, v in pw.ns_thermal_state.value_counts().items()}, ac_all=bool((pw.source == "AC Power").all()), lowpower_all_zero=bool((pw.lowpowermode == 0).all()))
out["offered_requests_azure"] = int(d[d.phase.isin(["Boff", "Bon", "D"])].offered.sum()); out["served_requests_azure"] = int(d[d.phase.isin(["Boff", "Bon", "D"])].served.sum()); out["shed"] = int(d.shed.sum())
json.dump(out, open(f"{R}/exp26_posthoc.json", "w"), indent=1, default=float); print(json.dumps(out, indent=1, default=float))
