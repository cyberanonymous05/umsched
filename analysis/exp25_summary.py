"""Summary of exp25 (Amendment 48): the concurrent stack with and without a real browser holding memory. Written before any cell of the experiment finished. Checks V1-V4. Writes results/exp25_summary.json, exp25_cells.csv.
V4 uses the median decode time per token over all served unmanaged requests with at least two tokens, pooled over seeds, with the browser against without it; the per-seed ratios are also reported."""
import glob, json, os, sys
import numpy as np, pandas as pd
from scipy import stats
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = os.path.join(ROOT, "results")
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "analysis"))
from revision_policy_extras import cell  # noqa: E402


def decode_ms(p):
    return [1e3 * (r["t_end"] - r["t_first"]) / (len(r["tok_t"]) - 1) for r in json.load(open(p + "results.json")) if not r["error"] and r["t_first"] and len(r["tok_t"]) >= 2]


rows, dec, unreadable = [], {}, []
for cond in ("off", "on"):
    for p in sorted(glob.glob(os.path.join(R, "raw", f"exp25_browser_{cond}", "*", ""))):
        if not os.path.exists(p + "results.json"):
            unreadable.append(p); continue
        m = json.load(open(p + "meta.json")); h = pd.read_csv(p + "host.csv"); r = cell(p.rstrip("/")); d = decode_ms(p)
        r.update(cond=cond, aborted=bool(m.get("aborted")), reason=str(m.get("abort_reason", "")), wired_max=float(h.wired.max() / 2 ** 30), swap_max=float(h.swap_used.max() / 2 ** 30), decode_ms_median=float(np.median(d)) if d else np.nan)
        rows.append(r); dec.setdefault((cond, r["policy"]), []).extend(d)
d = pd.DataFrame(rows); d.to_csv(f"{R}/exp25_cells.csv", index=False)


def paired(a, b):
    x = (a - b).dropna().to_numpy(); n = len(x)
    if n < 2: return dict(n=n, mean=float(x.mean()) if n else None)
    se = x.std(ddof=1) / np.sqrt(n); t = stats.t.ppf(.975, n - 1)
    return dict(n=n, mean=float(x.mean()), lo=float(x.mean() - t * se), hi=float(x.mean() + t * se), lower_in=int((x < 0).sum()))


g = lambda c, p: d[(d.cond == c) & (d.policy == p)].set_index("seed")
out = dict(cells=len(d), expected=30, cells_without_results=unreadable, aborted=d[d.aborted][["cond", "policy", "seed", "reason"]].to_dict("records"), wired_max_gib=float(d.wired_max.max()), swap_max_gib=float(d.swap_max.max()), levels={}, vs_unmanaged={}, browser_effect={})
pols = sorted(d.policy.unique())
for c in ("off", "on"):
    for p in pols:
        k = g(c, p)
        if len(k): out["levels"][f"{p}|{c}"] = dict(n=len(k), slo_offered=float(k.slo_offered.mean()), slo_decode=float(k.slo_decode.mean()), e2e_p50=float(k.e2e_p50.mean()), e2e_p95=float(k.e2e_p95.mean()), tokens_per_s=float(k.goodput_tps.mean()), shed=int(k.shed.sum()), wired_max=float(k.wired_max.max()), swap_max=float(k.swap_max.max()), decode_ms_median=float(np.median(dec[(c, p)])))
    for p in pols:
        if p != "unmanaged": out["vs_unmanaged"][f"{p}|{c}"] = {q: paired(g(c, p)[q], g(c, "unmanaged")[q]) for q in ("slo_offered", "slo_decode")}
for p in pols: out["browser_effect"][p] = {q: paired(g("on", p)[q], g("off", p)[q]) for q in ("slo_offered", "slo_decode", "e2e_p50", "e2e_p95", "goodput_tps")}
ratios = (g("on", "unmanaged").decode_ms_median / g("off", "unmanaged").decode_ms_median).dropna(); out["unmanaged_decode_ratio_pooled"] = float(np.median(dec[("on", "unmanaged")]) / np.median(dec[("off", "unmanaged")])); out["unmanaged_decode_ratio_by_seed"] = {int(k): float(v) for k, v in ratios.items()}
b = pd.read_csv(f"{R}/exp25_browser_mem.csv", names=["seed", "t", "browser_gib", "swap_gib"]); out["browser_gib"] = dict(median=float(b.browser_gib.median()), min=float(b.browser_gib.min()), max=float(b.browser_gib.max()), by_seed={int(k): float(v) for k, v in b.groupby("seed").browser_gib.median().items()})
pw = pd.read_csv(f"{R}/exp25_power.csv"); out["power"] = dict(samples=len(pw), thermal_levels={str(k): int(v) for k, v in pw.thermal_level.value_counts().items()}, ac_all=bool((pw.source == "AC Power").all()), lowpower_all_zero=bool((pw.lowpowermode == 0).all()))
out["V1"] = bool(len(out["aborted"]) == 0 and not unreadable)
out["V2"] = bool(abs(out["browser_effect"]["unmanaged"]["slo_offered"]["mean"]) <= .05)
out["V3"] = bool(all(v["slo_offered"]["mean"] <= .05 for k, v in out["vs_unmanaged"].items() if k.endswith("|on")))
out["V4"] = bool(abs(out["unmanaged_decode_ratio_pooled"] - 1) <= .10)
out["complete"] = bool(len(d) == 30 and not unreadable)
json.dump(out, open(f"{R}/exp25_summary.json", "w"), indent=1, default=float); print(json.dumps(out, indent=1, default=float))
