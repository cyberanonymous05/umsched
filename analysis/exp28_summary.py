"""Summary of exp28 (Amendment 52): low-power mode (lpm) against normal mode (normal), and the switch. Written while the low-power stage was running and before any of its results had been looked at
(a smoke test of the code had printed one bandwidth validation and one GPU power value). One field (GPU energy per token in the trace) was removed afterwards because it divided quantities over different time windows; the correct one is in exp28_posthoc.py. Usage: exp28_summary.py. Writes results/exp28_summary.json, exp28_cells.csv."""
import glob, json, os, sys
import numpy as np, pandas as pd
from scipy import stats
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = os.path.join(ROOT, "results"); sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "analysis"))
from revision_policy_extras import cell  # noqa: E402
from umsched.models import STACK  # noqa: E402
MODELS = list(STACK); G = 2 ** 30


def paired(a, b):
    x = (a - b).dropna().to_numpy(); n = len(x)
    if n < 2: return dict(n=n, mean=float(x.mean()) if n else None)
    se = x.std(ddof=1) / np.sqrt(n); t = stats.t.ppf(.975, n - 1)
    return dict(n=n, mean=float(x.mean()), lo=float(x.mean() - t * se), hi=float(x.mean() + t * se), lower_in=int((x < -1e-12).sum()), higher_in=int((x > 1e-12).sum()))


def iso(o):
    out = {}
    for k in MODELS:
        q = [x for r in o["isolated"] if r["model"] == k for x in r["reqs"]]; med = lambda f: float(np.median([f(x) for x in q])); mean = lambda f: float(np.mean([f(x) for x in q]))
        out[k] = dict(n=len(q), decode_tps=med(lambda x: x["decode_tps"]), prefill_tps=med(lambda x: x["prefill_tps"]), ttft=med(lambda x: x["ttft"]), peak_gb=med(lambda x: x["peak_gb"]), active_gb=med(lambda x: x["active_gb"]),
                      decode_bw=mean(lambda x: x["decode_bw"]["AMCC RD+WR"]["mean"]), prefill_bw=mean(lambda x: x["prefill_bw"]["AMCC RD+WR"]["mean"]), clipped=mean(lambda x: x["decode_bw"]["AMCC RD+WR"]["clipped"]),
                      decode_gpu_w=mean(lambda x: x["decode_gpu"]["gpu_w"]), prefill_gpu_w=mean(lambda x: x["prefill_gpu"]["gpu_w"]), decode_j_per_token=mean(lambda x: x["decode_gpu"]["gpu_j"] / (x["n"] - 1)), prefill_j_per_1k=mean(lambda x: x["prefill_gpu"]["gpu_j"] / 2.048),
                      decode_pstate=mean(lambda x: x["decode_gpu"]["pmean"]), prefill_pstate=mean(lambda x: x["prefill_gpu"]["pmean"]), decode_ppm=mean(lambda x: x["decode_gpu"]["ppm"]),
                      decode_round=[float(np.median([x["decode_tps"] for x in r["reqs"]])) for r in o["isolated"] if r["model"] == k])
    return out


def conc(o, i):
    tot = [float(np.mean([x["mean"] for x in c["series"]][2:])) for c in o["concurrent"]]; gw = [float(np.mean([x["gpu"]["gpu_w"] for x in c["series"]][2:])) for c in o["concurrent"]]; pm = [float(np.mean([x["gpu"]["pmean"] for x in c["series"]][2:])) for c in o["concurrent"]]; rate = {}
    for k in MODELS:
        v = [float(np.median([x["decode_tps"] for x in c["reqs"][k]])) for c in o["concurrent"]]; rate[k] = dict(median=float(np.median(v)), rounds=v, slowdown=i[k]["decode_tps"] / float(np.median(v)))
    return dict(total_bw=float(np.mean(tot)), bw_rounds=tot, gpu_w=float(np.mean(gw)), pstate=float(np.mean(pm)), rate=rate)


def trace(label):
    rows, dec = [], {}
    for p in sorted(glob.glob(f"{R}/raw/exp28_trace_{label}/*_unmanaged")):
        m = json.load(open(p + "/meta.json")); h = pd.read_csv(p + "/host.csv"); q = json.load(open(p + "/results.json")); d = [1e3 * (x["t_end"] - x["t_first"]) / (len(x["tok_t"]) - 1) for x in q if not x["error"] and x["t_first"] and len(x["tok_t"]) > 1]
        r = cell(p); s = int(m["seed"]); a, b = m["unix0"], m["unix0"] + m["dur"]; bw, gp = pd.read_csv(f"{R}/exp28_bw_{label}_s{s}.csv"), pd.read_csv(f"{R}/exp28_gpu_{label}_s{s}.csv"); bw, gp = bw[(bw.t >= a) & (bw.t <= b)], gp[(gp.t >= a) & (gp.t <= b)]
        pw = m["env"]["power"]; r.update(label=label, aborted=bool(m.get("aborted")), reason=str(m.get("abort_reason", "")), wired_max=float(h.wired.max() / G), swap_max=float(h.swap_used.max() / G), warn=float((h.pressure >= 2).mean()), unreadable=float((h.pressure < 0).mean()), decode_ms=float(np.median(d)), bw=float(bw.rdwr.mean()), gpu_w=float(gp.gpu_w.mean()), gpu_active=float(gp.active.mean()), lowpower=int(pw["lowpowermode"])); rows.append(r); dec[s] = d
    return pd.DataFrame(rows), dec


L, N = (json.load(open(f"{R}/exp28_{x}.json")) for x in ("lpm", "normal")); il, inn = iso(L), iso(N); cl, cn = conc(L, il), conc(N, inn)
out = dict(complete=dict(lpm=L["complete"], normal=N["complete"]), isolated=dict(lpm=il, normal=inn), concurrent=dict(lpm=cl, normal=cn), validation=dict(lpm=L["validation"], normal=N["validation"]))
out["change"] = {k: {q: il[k][q] / inn[k][q] - 1 for q in ("decode_tps", "prefill_tps", "ttft", "peak_gb", "decode_bw", "prefill_bw", "decode_gpu_w", "prefill_gpu_w", "decode_j_per_token", "prefill_j_per_1k")} for k in MODELS}
tl, dl = trace("lpm"); tn, dn = trace("normal"); pd.concat([tl, tn]).to_csv(f"{R}/exp28_cells.csv", index=False); x, y = tl.set_index("seed"), tn.set_index("seed")
out["trace"] = dict(levels={l: {q: float(t[q].mean()) for q in ("slo_offered", "slo_decode", "e2e_p50", "e2e_p95", "goodput_tps", "bw", "gpu_w", "gpu_active", "warn", "unreadable")} | dict(n=len(t), offered=int(t.offered.sum()), served=int(t.served.sum()), shed=int(t.shed.sum()), wired_max=float(t.wired_max.max()), swap_max=float(t.swap_max.max()), aborted=int(t.aborted.sum())) for l, t in (("lpm", tl), ("normal", tn))},
                    paired={q: paired(x[q], y[q]) for q in ("slo_offered", "slo_decode", "e2e_p50", "e2e_p95", "goodput_tps", "gpu_w", "bw", "wired_max")},
                    decode_ratio_pooled=float(np.median(sum(dl.values(), [])) / np.median(sum(dn.values(), []))), decode_ratio_by_seed={s: float(np.median(dl[s]) / np.median(dn[s])) for s in dl if s in dn})
# repeatability of normal mode against the earlier sessions of the same day and build (exp25, exp26 off cells, exp27), no prediction attached
rep = {}
for d in ("exp25_browser_off", "exp26_browser_off", "exp27_trace"):
    t = pd.DataFrame([cell(p) for p in sorted(glob.glob(f"{R}/raw/{d}/*_unmanaged"))]).set_index("seed"); j = y.index.intersection(t.index); rep[d] = dict(slo_offered=paired(y.loc[j].slo_offered, t.loc[j].slo_offered), e2e_p50=paired(y.loc[j].e2e_p50, t.loc[j].e2e_p50))
e27 = json.load(open(f"{R}/exp27_summary.json")); rep["isolated_decode_vs_exp27"] = {k: inn[k]["decode_tps"] / e27["isolated"][k]["decode_tps"] - 1 for k in MODELS}; out["repeatability"] = rep
s = json.load(open(f"{R}/exp28_switch.json")); sw = dict(flip=s["flip"], cycles=len(s["rows"]) // 4, errors=s["errors"])
if s["flip"]:
    d = pd.DataFrame([{k: v for k, v in r.items() if k != "tok"} for r in s["rows"]]); f = s["flip"]; pre, post = d[d.t_end < f - 1], d[d.t_start >= f + 30]; act = pd.DataFrame(s["active"]); sw.update(pre_cycles=int(len(pre) // 4), post_cycles=int(len(post) // 4), seconds_before=f - s["t0"], seconds_after=float(d.t_end.max() - f),
        active_pre=float(act[act.t < f].active_gb.median()), active_post=float(act[act.t >= f + 30].active_gb.median()), models={})
    for k in MODELS:
        a, b, h = pre[pre.model == k], post[post.model == k], d[(d.model == k) & (d.t_start >= f)]; m = b.decode_tps.median(); hit = h[h.decode_tps >= .9 * m]
        sw["models"][k] = dict(pre=float(a.decode_tps.median()), post=float(m), gain=float(m / a.decode_tps.median() - 1), worst_dev_post=float((b.decode_tps / m - 1).abs().max()), n_out_of_10pct=int(((b.decode_tps / m - 1).abs() > .10).sum()), first_request_at_90pct_after_s=float(hit.t_start.min() - f) if len(hit) else None, ttft_pre=float(a.ttft.median()), ttft_post=float(b.ttft.median()), gpu_w_pre=float(a.gpu_w.mean()), gpu_w_post=float(b.gpu_w.mean()), worst_dev_pre=float((a.decode_tps / a.decode_tps.median() - 1).abs().max()))
out["switch"] = sw
pw = pd.concat([pd.read_csv(f"{R}/exp28_power_{n}.csv").assign(part=n) for n in ("lpm", "switch", "normal")]); out["power"] = {n: dict(samples=len(g), thermal={str(a): int(b) for a, b in g.thermal_level.value_counts().items()}, ac=bool((g.source == "AC Power").all()), lowpower={str(a): int(b) for a, b in g.lowpowermode.value_counts().items()}) for n, g in pw.groupby("part")}
c = out["change"]; P = {}
P["LP1"] = bool(all(abs(c[k]["peak_gb"]) <= .01 for k in MODELS) and tl.wired_max.max() - tn.wired_max.max() <= 1.0)
P["LP2"] = bool(all(c[k]["decode_tps"] <= -.05 and c[k]["prefill_tps"] <= -.05 and c[k]["decode_tps"] >= -.60 for k in MODELS))
P["LP3"] = {k: bool(c[k]["prefill_tps"] < c[k]["decode_tps"]) for k in MODELS}; P["LP3_all"] = all(P["LP3"].values())
P["LP4"] = bool(all(cl["rate"][k]["slowdown"] >= 1.5 and abs(cl["rate"][k]["slowdown"] / cn["rate"][k]["slowdown"] - 1) <= .25 for k in MODELS))
P["LP5"] = {k: bool(c[k]["decode_j_per_token"] < 0) for k in MODELS}; P["LP5_all"] = all(P["LP5"].values())
P["LP6"] = bool(out["trace"]["paired"]["slo_offered"]["mean"] < 0 and all((t.served == t.offered).all() and not t.aborted.any() for t in (tl, tn)))
P["LP7"] = bool(s["flip"] and not s["errors"] and all(v["n_out_of_10pct"] == 0 for v in sw["models"].values()) and abs(sw["active_post"] / sw["active_pre"] - 1) <= .01) if s["flip"] else None
P["LP8"] = bool((pw.thermal_level == 0).all()); out["predictions"] = P
json.dump(out, open(f"{R}/exp28_summary.json", "w"), indent=1, default=float); print(json.dumps({k: v for k, v in out.items() if k not in ("validation",)}, indent=1, default=float))
