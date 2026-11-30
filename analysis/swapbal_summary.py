"""Summary of the swappable-ballast sweep (Amendment 29): single-target Gate-1-style cells, wired vs swappable vs swappable_incompressible ballast.
Reads results/raw/exp01_* (every run with a reasoner target, 64 new tokens). Checks predictions S1-S4. Writes results/swapbal_summary.json and results/swapbal_cells.csv.
"""
import glob, json, os
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GIB = 2 ** 30
rows = []
for mp in glob.glob(os.path.join(ROOT, "results", "raw", "exp01_*", "*", "meta.json")):
    m = json.load(open(mp)); cell = os.path.dirname(mp); run = os.path.basename(os.path.dirname(cell))
    if m.get("target") != "reasoner" or m.get("gen") != 64 or m.get("ctx") not in (2048, 8192, 16384):
        continue
    mode = m.get("ballast_mode", "wired")
    if "swapbal_c" in run: mode = "swappable"
    if "swapbal_i" in run: mode = "swappable_incompressible"
    res = json.load(open(os.path.join(cell, "results.json")))
    ok = [r for r in res if not r["error"] and r["t_first"] and r["n_gen_done"] > 1]
    if not ok or m.get("aborted"):
        continue
    host = pd.read_csv(os.path.join(cell, "host.csv"))
    rows.append(dict(mode=mode, run=run, ballast=m["ballast_gib"], ctx=m["ctx"], n=len(ok), ttft_s=float(np.median([r["t_first"] - r["t_arrival"] for r in ok])),
                     decode_ms=float(np.median([1e3 * (r["t_end"] - r["t_first"]) / (r["n_gen_done"] - 1) for r in ok])), wired_max_gib=float(host.wired.max() / GIB),
                     swap_max_gib=float(host.swap_used.max() / GIB), pressure_max=int(host.pressure.max()), aborted=bool(m.get("aborted"))))
d = pd.DataFrame(rows); d.to_csv(os.path.join(ROOT, "results", "swapbal_cells.csv"), index=False)
t = d.groupby(["mode", "ballast", "ctx"]).agg(ttft_s=("ttft_s", "median"), decode_ms=("decode_ms", "median"), wired_max_gib=("wired_max_gib", "max"), swap_max_gib=("swap_max_gib", "max"), pressure_max=("pressure_max", "max"), n_cells=("n", "size")).reset_index()
base = t[(t.ballast == 0)].groupby("ctx")[["ttft_s", "decode_ms"]].median()
out = {"table": t.round(3).to_dict("records")}
def ratio(row, ref): return dict(ttft=row.ttft_s / ref.ttft_s, dec=row.decode_ms / ref.decode_ms)
for mode in ("swappable", "swappable_incompressible"):
    s = t[(t["mode"] == mode) & (t.ballast > 0)]
    rs = [ratio(r, base.loc[r.ctx]) for r in s.itertuples()]
    out[mode] = dict(max_ttft_ratio_vs_ballast0=max(x["ttft"] for x in rs), max_decode_ratio_vs_ballast0=max(x["dec"] for x in rs))
    w = t[(t["mode"] == "wired")]
    cmp = []
    for r in s.itertuples():
        ref = w[(w.ballast == r.ballast) & (w.ctx == r.ctx)]
        if len(ref):
            cmp.append(dict(ballast=r.ballast, ctx=r.ctx, ttft_vs_wired=r.ttft_s / ref.ttft_s.iloc[0], dec_vs_wired=r.decode_ms / ref.decode_ms.iloc[0]))
    out[mode]["vs_wired"] = cmp
    out[mode]["S3_ok"] = bool(all(c["ttft_vs_wired"] <= 1.05 and c["dec_vs_wired"] <= 1.05 for c in cmp)) if cmp else None
out["S1"] = bool(out["swappable"]["max_ttft_ratio_vs_ballast0"] <= 1.05 and out["swappable"]["max_decode_ratio_vs_ballast0"] <= 1.05)
if "swappable_incompressible" in out and (t["mode"] == "swappable_incompressible").any():
    out["S2"] = bool(out["swappable_incompressible"]["max_decode_ratio_vs_ballast0"] <= 1.05 and out["swappable_incompressible"]["max_ttft_ratio_vs_ballast0"] <= 1.10)
out["S4_all_below_13_wired"] = bool(t[t["mode"].str.startswith("swappable")].wired_max_gib.max() < 13.0)
out["max_wired_swappable_gib"] = float(t[t["mode"].str.startswith("swappable")].wired_max_gib.max())
json.dump(out, open(os.path.join(ROOT, "results", "swapbal_summary.json"), "w"), indent=1, default=float)
pd.set_option("display.width", 220); print(t.round(2).to_string(index=False)); print({k: v for k, v in out.items() if k != "table"})
