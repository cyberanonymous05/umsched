"""Summarize a powermetrics session (Amendment 36): mean CPU, GPU, ANE and combined power per phase, thermal pressure. Usage: python analysis/powermetrics_summary.py
Reads results/powermetrics_session.txt and results/energy_phases.txt; writes results/powermetrics_summary.json."""
import datetime as dt, json, os, re
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
txt = open(os.path.join(ROOT, "results", "powermetrics_session.txt"), errors="ignore").read()
blocks = re.split(r"\*\*\* Sampled system activity \(", txt)[1:]
rows = []
for b in blocks:
    m = re.match(r"\w+ (\w+ +\d+ [\d:]+ \d+)", b)
    t = dt.datetime.strptime(re.sub(r" +", " ", m.group(1)), "%b %d %H:%M:%S %Y").timestamp() if m else None
    g = lambda pat: (float(re.search(pat, b).group(1)) if re.search(pat, b) else None)
    rows.append(dict(t=t, cpu=g(r"CPU Power: (\d+) mW"), gpu=g(r"GPU Power: (\d+) mW"), ane=g(r"ANE Power: (\d+) mW"), comb=g(r"Combined Power \(CPU \+ GPU \+ ANE\): (\d+) mW"),
                     therm=(re.search(r"Current pressure level: (\w+)", b).group(1) if re.search(r"Current pressure level: (\w+)", b) else None)))
ph = {}
for line in open(os.path.join(ROOT, "results", "energy_phases.txt")):
    k, ts, *_ = line.split(); ph[k] = float(ts)
out = {"samples": len(rows)}
for name, (a, b) in dict(idle=("idle_start", "idle_end"), unmanaged=("unmanaged_start", "unmanaged_end"), edf_cap2=("edf_start", "edf_end"), idle2=("idle2_start", "idle2_end")).items():
    r = [x for x in rows if x["t"] and ph[a] <= x["t"] <= ph[b] and x["comb"] is not None]
    if r:
        mean = lambda k: sum(x[k] for x in r) / len(r)
        out[name] = dict(n=len(r), cpu_mw=mean("cpu"), gpu_mw=mean("gpu"), ane_mw=mean("ane"), combined_mw=mean("comb"), energy_j=mean("comb") / 1000 * (ph[b] - ph[a]), thermal=sorted({x["therm"] for x in r if x["therm"]}))
if "unmanaged" in out and "edf_cap2" in out:
    out["E1_within_20pct"] = abs(out["edf_cap2"]["combined_mw"] / out["unmanaged"]["combined_mw"] - 1) <= 0.20
    out["E2_gpu_above_idle_2W"] = bool(out["unmanaged"]["gpu_mw"] - out["idle"]["gpu_mw"] > 2000 and out["edf_cap2"]["gpu_mw"] - out["idle"]["gpu_mw"] > 2000)
    out["E3_thermal_nominal"] = all(set(out[k]["thermal"]) <= {"Nominal"} for k in ("idle", "unmanaged", "edf_cap2", "idle2") if k in out)
json.dump(out, open(os.path.join(ROOT, "results", "powermetrics_summary.json"), "w"), indent=1); print(json.dumps(out, indent=1))
