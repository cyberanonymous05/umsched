"""Post hoc checks for Amendment 52 (after exp28_summary.py; nothing here was predicted). Writes results/exp28_posthoc.json.
(1) decode-time distribution of the trace cells in both modes; (2) GPU energy per generated token over the whole span of each cell (the energy_per_token field first written by exp28_summary.py divided a mean
power over the 90 s of arrivals by a rate over the longer serving span and was wrong; it was removed); (3) the request in flight at the switch; (4) could an October cell have run in low-power mode? The power state was
not recorded before Amendment 47. Low-power mode slows the isolated prefill 1.67-1.70 times and the decode 1.12-1.19 times, A first version that took the smallest prefill or decode ratio of any request did not separate the modes (4 of 5 low-power cells passed) and was dropped; the version kept uses prefills that overlap no other request and take at least 0.2 s in isolation."""
import glob, json, os, sys
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = os.path.join(ROOT, "results"); out = {}
D, E = {}, {}
for l in ("lpm", "normal"):
    for p in sorted(glob.glob(f"{R}/raw/exp28_trace_{l}/*_unmanaged")):
        m = json.load(open(p + "/meta.json")); q = [x for x in json.load(open(p + "/results.json")) if not x["error"] and len(x["tok_t"]) > 1]; s = int(m["seed"]); a = m["unix0"]; off = a - m["mono0"]; b = max(x["t_end"] for x in q) + off
        D.setdefault(l, {})[s] = [1e3 * (x["t_end"] - x["t_first"]) / (len(x["tok_t"]) - 1) for x in q]
        g = pd.read_csv(f"{R}/exp28_gpu_{l}_s{s}.csv").sort_values("t"); dt = g.t.diff().fillna(1.0); k = (g.t - dt >= a) & (g.t <= b + 1); n = sum(len(x["tok_t"]) for x in q); t = sum(x["n_prompt"] for x in q)
        E.setdefault(l, {})[s] = dict(joule=float((g.gpu_w * dt)[k].sum()), generated=n, prompt=t, span_s=float(b - a), covered_s=float(dt[k].sum()))
d = {l: np.concatenate(list(v.values())) for l, v in D.items()}
out["decode_ms"] = {l: dict(n=len(v), p50=float(np.percentile(v, 50)), p95=float(np.percentile(v, 95)), mean=float(v.mean())) for l, v in d.items()}; out["decode_ms_by_seed_p50"] = {l: {s: float(np.median(x)) for s, x in v.items()} for l, v in D.items()}; out["decode_ms_by_seed_p95"] = {l: {s: float(np.percentile(x, 95)) for s, x in v.items()} for l, v in D.items()}
out["energy"] = E; out["energy_total"] = {l: dict(joule=sum(x["joule"] for x in v.values()), generated=sum(x["generated"] for x in v.values()), j_per_generated=sum(x["joule"] for x in v.values()) / sum(x["generated"] for x in v.values()), span_s=sum(x["span_s"] for x in v.values()), mean_w=sum(x["joule"] for x in v.values()) / sum(x["covered_s"] for x in v.values())) for l, v in E.items()}
out["energy_ratio_by_seed"] = {s: (E["lpm"][s]["joule"] / E["lpm"][s]["generated"]) / (E["normal"][s]["joule"] / E["normal"][s]["generated"]) for s in E["lpm"]}
s = json.load(open(f"{R}/exp28_switch.json")); f = s["flip"]; r = [x for x in s["rows"] if x["t_start"] < f <= x["t_end"]][0]; g = np.diff(r["tok"]) * 1e3; nx = [x for x in s["rows"] if x["t_start"] >= f]
out["in_flight"] = dict(model=r["model"], start=r["t_start"] - f, end=r["t_end"] - f, decode_tps=r["decode_tps"], ttft=r["ttft"], max_gap_ms=float(g.max()), median_gap_ms=float(np.median(g)), pstate=r["pmean"], ppm=r["ppm"]); out["next_request"] = dict(model=nx[0]["model"], start=nx[0]["t_start"] - f, decode_tps=nx[0]["decode_tps"], ttft=nx[0]["ttft"], pstate=nx[0]["pmean"], ppm=nx[0]["ppm"])
pre = [x for x in s["rows"] if x["t_end"] < f - 1]; post = [x for x in s["rows"] if x["t_start"] >= f + 30]; out["switch_levels"] = {n: dict(ppm=float(np.mean([x["ppm"] for x in v])), pstate=float(np.mean([x["pmean"] for x in v])), gpu_w=float(np.mean([x["gpu_w"] for x in v])), cycles=len(v) // 4, max_gap_ratio=float(max((np.diff(x["tok"]).max() / np.median(np.diff(x["tok"]))) for x in v))) for n, v in (("before", pre), ("after", post))}
o = pd.read_csv(f"{R}/pooled_shielding.csv"); sys.path.insert(0, ROOT + "/analysis"); import pooled_shielding as ps  # noqa: E402
_, iso_p = ps.isolated_curves()


def solo_prefills(paths):
    """Requests of at least 1,024 prompt tokens whose isolated prefill takes at least 0.2 s and that overlap no other request during their prefill (overlap below 5% of it)."""
    z = []
    for p in paths:
        q = [x for x in json.load(open(p + "/results.json")) if not x["error"] and x.get("t_first") and x.get("t_end") and x.get("t_start")]; iv = [(x["t_start"], x["t_end"]) for x in q]
        for x in q:
            if (x.get("kv_bits") or 16) != 16 or x.get("max_kv_size") or x["n_prompt"] < 1024: continue
            a, b, i0 = x["t_start"], x["t_first"], iso_p(x["model"], x["n_prompt"])
            if b <= a or i0 < .2: continue
            if sum(max(0.0, min(e, b) - max(u, a)) for u, e in iv) / (b - a) - 1 > .05: continue
            z.append(dict(cell_id="/".join(p.split("/")[-2:]), model=x["model"], n=x["n_prompt"], ratio=(b - a) / i0))
    return pd.DataFrame(z)


def summ(z):
    m = z.groupby("cell_id").ratio.min(); return dict(requests=len(z), cells=len(m), request_min=float(z.ratio.min()), request_median=float(z.ratio.median()), request_max=float(z.ratio.max()), cell_min_max=float(m.max()), cell_min_median=float(m.median()))


lo, no = (solo_prefills(sorted(glob.glob(f"{R}/raw/exp28_trace_{l}/*_unmanaged"))) for l in ("lpm", "normal"))
cells = sorted(o.cell_id.unique()); oc = solo_prefills([f"{R}/raw/{c}" for c in cells]); m = oc.groupby("cell_id").ratio.min(); thr = 1.45   # between the largest normal (1.25) and the smallest low-power (1.62) ratio of exp28
out["power_state_signature"] = dict(threshold=thr, lpm_trace=summ(lo), normal_trace=summ(no), october=summ(oc) | dict(all_cells=len(cells), cells_with_a_usable_request=len(m), cells_below_threshold=int((m < thr).sum()), cells_above=m[m >= thr].to_dict(), share_of_requests_below=float((oc.ratio < thr).mean()), cells_without=len(cells) - len(m)))
cal = {m_: np.median([r["ttft_s"] for r in c["raw"] if r["ctx"] == 2048]) for m_, c in json.load(open(f"{R}/calibration.json"))["models"].items()}; es = json.load(open(f"{R}/exp28_summary.json"))["isolated"]
out["october_calibration_ttft_2k"] = {k: dict(october=float(v), normal=es["normal"][k]["ttft"], lpm=es["lpm"][k]["ttft"]) for k, v in cal.items()}
json.dump(out, open(f"{R}/exp28_posthoc.json", "w"), indent=1, default=float); print(json.dumps({k: out[k] for k in ("power_state_signature", "october_calibration_ttft_2k")}, indent=1, default=float))
