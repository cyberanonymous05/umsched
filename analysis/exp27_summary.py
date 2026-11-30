"""Summary of exp27 (Amendment 51): memory bandwidth of isolated and concurrent decoding. Written after round 0 of the run had been looked at and before the rest; predictions BW1-BW4 were fixed earlier.
BW1 uses the raw counter mean (idle not subtracted) against weights x measured decode rate. Post hoc: the same with the KV bytes read per generated token added. Writes results/exp27_summary.json."""
import glob, json, os, sys
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = os.path.join(ROOT, "results"); sys.path.insert(0, ROOT)
from umsched.models import STACK
CAL = json.load(open(f"{R}/calibration.json"))["models"]; o = json.load(open(f"{R}/exp27_membw.json")); G = 2 ** 30 / 1e9; CTX = 2048
val = o["validation"]; idle = val[0]["rdwr"]; out = dict(validation=[{k: round(v, 2) for k, v in r.items()} for r in val], idle_gbs=round(idle, 2)); out["validation_rel_err"] = {str(r["readers"]): round(r["rdwr"] / r["true"] - 1, 3) for r in val if r["readers"] and r["clipped"] < .5}
iso = {}
for r in o["isolated"]:
    for x in r["reqs"]:
        for ph in ("prefill", "decode"): iso.setdefault((r["model"], r["round"], ph), []).append(dict(bw=x[f"{ph}_bw"]["AMCC RD+WR"]["mean"], clip=x[f"{ph}_bw"]["AMCC RD+WR"]["clipped"], rate=x[f"{ph}_tps"]))
res, per_round = {}, {}
for k in STACK:
    d = [z for (m, rd, ph), v in iso.items() if m == k and ph == "decode" for z in v]; p = [z for (m, rd, ph), v in iso.items() if m == k and ph == "prefill" for z in v]
    tps = float(np.median([z["rate"] for z in d])); bw = float(np.mean([z["bw"] for z in d])); w = CAL[k]["weights_gb"] * G; kv = CTX * STACK[k].kv_bytes_per_token(16) / 1e9
    res[k] = dict(n=len(d), decode_bw=bw, decode_clipped=float(np.mean([z["clip"] for z in d])), prefill_bw=float(np.mean([z["bw"] for z in p])), decode_tps=tps, prefill_tps=float(np.median([z["rate"] for z in p])), weights_gb=w, kv_read_gb=kv, weights_x_rate=w * tps, weights_plus_kv_x_rate=(w + kv) * tps,
                  ratio_weights=bw / (w * tps), ratio_weights_kv=bw / ((w + kv) * tps), decode_bw_round=[float(np.mean([z["bw"] for z in v])) for (m, rd, ph), v in sorted(iso.items()) if m == k and ph == "decode"])
conc = {}
tot = []
for c in o["concurrent"]:
    s = [x["mean"] for x in c["series"]][2:]; tot.append(float(np.mean(s)))
    for k, v in c["reqs"].items(): conc.setdefault(k, []).append(float(np.median([x["decode_tps"] for x in v])))
out["isolated"] = res; out["concurrent"] = dict(total_bw_mean=float(np.mean(tot)), total_bw_by_round=tot, clipped=float(np.mean([x["clipped"] for c in o["concurrent"] for x in c["series"]])),
    rate={k: dict(median=float(np.median(v)), isolated=res[k]["decode_tps"], slowdown=res[k]["decode_tps"] / float(np.median(v))) for k, v in conc.items()})
hi = max(r["decode_bw"] for r in res.values()); out["BW1"] = {k: bool(abs(r["ratio_weights"] - 1) <= .25) for k, r in res.items()}; out["BW1_all"] = all(out["BW1"].values())
out["BW2"] = bool(out["concurrent"]["total_bw_mean"] <= 1.15 * hi and all(v["slowdown"] >= 1.5 for v in out["concurrent"]["rate"].values())); out["BW3"] = bool(all(r["prefill_bw"] < r["decode_bw"] for r in res.values()))
tr = []
for f in sorted(glob.glob(f"{R}/exp27_trace_bw_s*.csv")):
    d = pd.read_csv(f); m = json.load(open(f"{R}/raw/exp27_trace/b0_l1_s{f[-6:-4]}_unmanaged/meta.json")); a, b = m["unix0"], m["unix0"] + m["dur"] + 60; d = d[(d.t >= a) & (d.t <= a + m["dur"])]
    tr.append(dict(seed=int(m["seed"]), n=len(d), mean=float(d.rdwr.mean()), share_over_100=float((d.rdwr > 100).mean()), hi100_time=float(d.hi100.mean()), clipped=float(d.clipped.mean())))
out["trace"] = tr
if tr: out["BW4"] = bool(all(20 <= t["mean"] <= 75 for t in tr) and all(t["share_over_100"] < .25 for t in tr))
pw = pd.read_csv(f"{R}/exp27_power.csv"); out["power"] = dict(samples=len(pw), thermal_levels={str(k): int(v) for k, v in pw.thermal_level.value_counts().items()}, ac_all=bool((pw.source == "AC Power").all()))
json.dump(out, open(f"{R}/exp27_summary.json", "w"), indent=1, default=float); print(json.dumps({k: v for k, v in out.items() if k not in ("validation",)}, indent=1, default=float)[:6500])
