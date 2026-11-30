"""Evaluate Amendment 55 predictions TP1-TP5 from results/exp29_thermal.json. Usage: python3 analysis/exp29_summary.py results/exp29_thermal.json results/exp29_summary.json"""
import json, statistics as st, sys

d = json.load(open(sys.argv[1]))
rows, pw, ph = d["rows"], d["power"], {p["name"]: p for p in d["phases"]}
models = sorted({r["model"] for r in rows}, key=lambda k: ["router", "extractor", "summarizer", "reasoner"].index(k) if k in ["router", "extractor", "summarizer", "reasoner"] else 9)


def levels(a, b):
    """thermal levels of power samples within [a, b] (plus the last sample before a)."""
    before = [p for p in pw if p["t"] <= a]
    inside = [p["thermal"] for p in pw if a <= p["t"] <= b]
    return ([before[-1]["thermal"]] if before else []) + inside


for r in rows:
    lv = levels(r["t_start"], r["t_end"]); r["lv_min"], r["lv_max"] = min(lv), max(lv)

med = lambda xs: st.median(xs) if xs else None
pct = lambda a, b: None if (a is None or b is None) else 100 * (a / b - 1)
out = dict(n_rows=len(rows), errors=d["errors"], stop=d["stop"], complete=d["complete"], build=d["build"], ncpu=d["ncpu"], phases={})
for n, p in ph.items():
    out["phases"][n] = dict(secs=round(p.get("t_end", 0) - p["t_start"], 1), ended_by=p.get("ended_by"), n=len([r for r in rows if r["phase"] == n]))

# thermal level series
lvB = [p["thermal"] for p in pw if "B" in ph and ph["B"]["t_start"] <= p["t"] <= ph["B"].get("t_end", 1e18)]
out["max_level_all"] = max(p["thermal"] for p in pw); out["max_level_B"] = max(lvB) if lvB else None
out["level_counts_all"] = {str(k): sum(1 for p in pw if p["thermal"] == k) for k in sorted({p["thermal"] for p in pw})}
out["ns_counts_all"] = {str(k): sum(1 for p in pw if p["ns"] == k) for k in sorted({p["ns"] for p in pw})}
out["power_sources"] = sorted({p["source"] for p in pw}); out["lpm"] = sorted({p["lowpowermode"] for p in pw})
out["battery_pct_range"] = [min(p["battery_pct"] for p in pw), max(p["battery_pct"] for p in pw)]
# longest run of level >= 1 in phase B
best = cur = 0; prev = None
for p in pw:
    if "B" in ph and ph["B"]["t_start"] <= p["t"] <= ph["B"].get("t_end", 1e18) and p["thermal"] >= 1:
        cur = cur + (p["t"] - prev if prev else 0); prev = p["t"]; best = max(best, cur)
    else:
        cur = 0; prev = None
out["longest_level_ge1_secs_B"] = round(best, 1)
if "B" in ph:
    first = [p["t"] - ph["B"]["t_start"] for p in pw if ph["B"]["t_start"] <= p["t"] and p["thermal"] >= 1]
    out["first_level_ge1_after_B_start_s"] = round(first[0], 1) if first else None

# TP1
out["TP1"] = dict(held=bool(lvB) and max(lvB) >= 1)

# per model tables
A = {k: [r for r in rows if r["phase"] == "A" and r["model"] == k] for k in models}
B0 = {k: [r for r in rows if r["phase"] == "B" and r["model"] == k and r["lv_max"] == 0] for k in models}
B1 = {k: [r for r in rows if r["phase"] == "B" and r["model"] == k and r["lv_min"] >= 1] for k in models}
tC = ph["C"]["t_end"] if "C" in ph and "t_end" in ph["C"] else None
Clast = {k: [r for r in rows if r["phase"] == "C" and r["model"] == k and tC and r["t_start"] >= tC - 120] for k in models}
tab = {}
for k in models:
    f = lambda rs, key: med([r[key] for r in rs if r.get(key) is not None])
    tab[k] = dict(nA=len(A[k]), nB0=len(B0[k]), nB1=len(B1[k]), nClast=len(Clast[k]),
                  decA=f(A[k], "decode_tps"), decB0=f(B0[k], "decode_tps"), decB1=f(B1[k], "decode_tps"), decClast=f(Clast[k], "decode_tps"),
                  ttftA=f(A[k], "ttft"), ttftB0=f(B0[k], "ttft"), ttftB1=f(B1[k], "ttft"), ttftClast=f(Clast[k], "ttft"),
                  gpuwA=f(A[k], "gpu_w"), gpuwB0=f(B0[k], "gpu_w"), gpuwB1=f(B1[k], "gpu_w"),
                  pmeanA=f(A[k], "pmean"), pmeanB0=f(B0[k], "pmean"), pmeanB1=f(B1[k], "pmean"),
                  ppmA=f(A[k], "ppm"), ppmB0=f(B0[k], "ppm"), ppmB1=f(B1[k], "ppm"),
                  bwA=f(A[k], "bw"), bwB0=f(B0[k], "bw"), bwB1=f(B1[k], "bw"))
    t = tab[k]; t["B1_vs_B0_pct"] = pct(t["decB1"], t["decB0"]); t["B0_vs_A_pct"] = pct(t["decB0"], t["decA"]); t["Clast_vs_A_pct"] = pct(t["decClast"], t["decA"])
    t["ttft_B1_vs_B0_pct"] = pct(t["ttftB1"], t["ttftB0"]); t["ttft_B0_vs_A_pct"] = pct(t["ttftB0"], t["ttftA"])
out["per_model"] = tab

# TP2
if best >= 120:
    ok = [tab[k]["B1_vs_B0_pct"] is not None and tab[k]["B1_vs_B0_pct"] <= -3 for k in models]
    out["TP2"] = dict(tested=True, held=all(ok), per_model={k: tab[k]["B1_vs_B0_pct"] for k in models})
else:
    out["TP2"] = dict(tested=False, reason=f"longest level>=1 run in B {best:.0f} s < 120 s")
# TP3
act = d["active"]; a0 = next(x["active_gb"] for x in act if x["when"] == "start"); a1 = next((x["active_gb"] for x in act if x["when"] == "end"), None)
out["TP3"] = dict(held=(not d["errors"]) and a1 is not None and abs(a1 / a0 - 1) <= 0.01, errors=len(d["errors"]), active_start=a0, active_end=a1,
                  active_diff_pct=None if a1 is None else 100 * (a1 / a0 - 1))
# TP4
if "B" in ph and "loops_stopped" in ph["B"]:
    ls = ph["B"]["loops_stopped"]; after = [p for p in pw if ls <= p["t"] <= ls + 300]
    back = next((p["t"] - ls for p in after if p["thermal"] == 0), None)
    lv_at_stop = levels(ls, ls)[0] if levels(ls, ls) else None
    ok_c = [tab[k]["Clast_vs_A_pct"] is not None and abs(tab[k]["Clast_vs_A_pct"]) <= 3 for k in models]
    out["TP4"] = dict(held=(back is not None) and all(ok_c), level_at_stop=lv_at_stop, back_to_0_after_s=back, per_model={k: tab[k]["Clast_vs_A_pct"] for k in models},
                      tested="C" in ph)
# TP5
ok5 = [tab[k]["B0_vs_A_pct"] is not None and abs(tab[k]["B0_vs_A_pct"]) <= 10 for k in models]
out["TP5"] = dict(held=all(ok5), per_model={k: tab[k]["B0_vs_A_pct"] for k in models})

js = json.dumps(out, indent=1, default=str)
print(js)
if len(sys.argv) > 2:
    open(sys.argv[2], "w").write(js + "\n")
