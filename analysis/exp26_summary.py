"""Summary of exp26 (Amendment 50): the pressure-aware controllers rerun with the repaired memory-pressure reader. Written before any cell of the experiment existed.
Four phases: A chains without ballast, B Azure trace without/with the browser, C chains with 6 GiB swappable ballast, D Azure trace with 6 GiB swappable ballast and the victim. Every comparison is
paired over seeds against the unmanaged cells of the SAME phase and session. Aborted cells stay in (unfinished requests violate the SLO, as in the October analysis); a second pass drops seeds with an aborted cell.
Usage: exp26_summary.py [--dry --dirs A=dir,...] (a dry run on older folders, writes nothing). Writes results/exp26_summary.json, exp26_cells.csv."""
import argparse, glob, json, os, sys
import numpy as np, pandas as pd
from scipy import stats
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = os.path.join(ROOT, "results")
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "analysis"))
from revision_policy_extras import cell as azure_cell  # noqa: E402
from umsched.policies import PREFILL_TPS, SLO_TTFT_S  # noqa: E402
G = 2 ** 30
DEF = dict(A="exp26_chain_b0", Boff="exp26_browser_off", Bon="exp26_browser_on", C="exp26_chain_swap6", D="exp26_swap6")
EXPECTED = dict(A=10, Boff=10, Bon=10, C=10, D=15)


def chain_cell(path):
    """Same definitions as analysis/chain_summary.py and chain_swap_summary.py."""
    m = json.load(open(path + "/meta.json")); by = {}
    for r in json.load(open(path + "/results.json")): by.setdefault(m["chain_of"][str(r["rid"])], {})[r["model"]] = r
    n = m["n_chains"]; done = ok = 0; e2e = []; shed = 0
    for c in range(n):
        steps = by.get(c, {}); shed += any(s["error"] == "shed" for s in steps.values())
        if len(steps) == 4 and all(not s["error"] and s["t_first"] for s in steps.values()):
            done += 1; ok += all((s["t_first"] - s["t_arrival"]) <= max(SLO_TTFT_S[s["model"]], 3.0 * s["n_prompt"] / PREFILL_TPS[s["model"]]) for s in steps.values())
            e2e.append(max(s["t_end"] for s in steps.values()) - steps["router"]["t_arrival"])
    return dict(policy=m["policy"], seed=m["seed"], chains=n, completed=done / max(1, n), chain_slo=ok / max(1, n), e2e_p50=float(np.median(e2e)) if e2e else np.nan, e2e_p95=float(np.percentile(e2e, 95)) if e2e else np.nan, shed=shed)


def host(path):
    h = pd.read_csv(path + "/host.csv"); p = h.pressure
    so = (h.swapouts.diff().fillna(0) > 0)
    return dict(wired_max=float(h.wired.max() / G), swap_max=float(h.swap_used.max() / G), avail_min=float(h.avail.min() / G), samples=len(h), unreadable=float((p < 0).mean()), warn=float((p >= 2).mean()), critical=float((p >= 4).mean()),
                warn_no_swapout=float((~so[p >= 2]).mean()) if (p >= 2).any() else np.nan)


def paired(a, b):
    x = (a - b).dropna().to_numpy(); n = len(x)
    if n < 2: return dict(n=n, mean=float(x.mean()) if n else None)
    se = x.std(ddof=1) / np.sqrt(n); t = stats.t.ppf(.975, n - 1)
    return dict(n=n, mean=float(x.mean()), lo=float(x.mean() - t * se), hi=float(x.mean() + t * se), lower_in=int((x < -1e-12).sum()), higher_in=int((x > 1e-12).sum()))


def analyse(dirs):
    rows, unreadable = [], []
    for ph, name in dirs.items():
        for p in sorted(glob.glob(os.path.join(R, "raw", name, "*", ""))):
            if not os.path.exists(p + "results.json"): unreadable.append(p); continue
            p = p.rstrip("/"); m = json.load(open(p + "/meta.json"))
            r = (chain_cell if ph in "AC" else azure_cell)(p); r.update(phase=ph, aborted=bool(m.get("aborted")), reason=str(m.get("abort_reason", "")), error=str(m.get("cell_error", "")), build=m["env"].get("build"), **host(p)); rows.append(r)
    d = pd.DataFrame(rows); out = dict(cells=len(d), cells_without_results=unreadable, aborted=d[d.aborted][["phase", "policy", "seed", "reason"]].to_dict("records"), builds=sorted(set(map(str, d.build))), phases={})
    for ph in dirs:
        k = d[d.phase == ph]
        if not len(k): continue
        keys = ["chain_slo", "completed", "e2e_p50", "e2e_p95"] if ph in "AC" else ["slo_offered", "slo_decode", "e2e_p50", "e2e_p95", "goodput_tps"]; bad = set(k[k.aborted].seed)
        o = dict(cells=len(k), wired_max=float(k.wired_max.max()), swap_max=float(k.swap_max.max()), avail_min=float(k.avail_min.min()), unreadable=float(np.average(k.unreadable, weights=k.samples)), warn=float(np.average(k.warn, weights=k.samples)),
                 critical=float(np.average(k.critical, weights=k.samples)), warn_no_swapout=float((k.warn_no_swapout * k.warn * k.samples).sum() / (k.warn * k.samples).sum()) if (k.warn > 0).any() else None, warn_by_policy={}, levels={}, vs_unmanaged={}, vs_unmanaged_no_aborted_seeds={})
        base = k[k.policy == "unmanaged"].set_index("seed")
        for pol, g in k.groupby("policy"):
            o["warn_by_policy"][pol] = float(np.average(g.warn, weights=g.samples)); g = g.set_index("seed")
            o["levels"][pol] = {**{q: float(g[q].mean()) for q in keys}, "n": len(g), "shed": int(g.shed.sum())}
            if pol == "unmanaged": continue
            o["vs_unmanaged"][pol] = {q: paired(g[q], base[q]) for q in keys}
            if bad: o["vs_unmanaged_no_aborted_seeds"][pol] = {q: paired(g[q][~g.index.isin(bad)], base[q][~base.index.isin(bad)]) for q in keys}
            if ph in "AC": o["vs_unmanaged"][pol]["p50_within_10pct"] = int((((g.e2e_p50 - base.e2e_p50) / base.e2e_p50).abs() <= .10).sum())
        out["phases"][ph] = o
    return d, out


def predictions(out):
    P = out["phases"]; T = "pressure_aware_tuned"; ok = lambda ph: ph in P
    s = lambda ph, pol, q: P[ph]["vs_unmanaged"][pol][q]
    k = {}
    k["K1"] = bool(all(v["unreadable"] <= .01 for v in P.values()))
    k["K2"] = bool(not out["aborted"] and not out["cells_without_results"])
    if ok("A"): k["K3a"], k["K3b"] = bool(s("A", T, "chain_slo")["higher_in"] == 0), bool(s("A", T, "p50_within_10pct") >= 4)
    if ok("C"): k["K4"] = bool(abs(s("C", T, "chain_slo")["mean"]) <= .05)
    if ok("D"): k["K5"] = bool(all(s("D", p, "slo_offered")["mean"] <= .05 for p in ("pressure_aware", T))); k["K7"] = bool(all(s("D", p, "slo_offered")["mean"] < 0 for p in ("pressure_aware", T))); k["K8"] = bool(P["D"]["warn"] >= .05)
    if ok("Bon"): k["K6"] = bool(s("Bon", T, "slo_offered")["mean"] <= .05)
    return k


if __name__ == "__main__":
    ap = argparse.ArgumentParser(); ap.add_argument("--dirs", default="", help="dry run: A=dir,Boff=dir,..."); ap.add_argument("--dry", action="store_true"); a = ap.parse_args()
    dirs = {**DEF, **dict(x.split("=") for x in a.dirs.split(",") if x)}
    d, out = analyse(dirs); out["expected_cells"] = EXPECTED; out["predictions"] = predictions(out); out["complete"] = bool(len(d) == sum(EXPECTED.values()))
    if not a.dry: d.to_csv(f"{R}/exp26_cells.csv", index=False); json.dump(out, open(f"{R}/exp26_summary.json", "w"), indent=1, default=float)
    print(json.dumps(out, indent=1, default=float))
