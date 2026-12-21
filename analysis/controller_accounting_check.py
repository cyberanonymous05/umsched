"""Controller accounting check (third version; no new runs).

The controllers compute headroom H = S - m - sum_j C_j, where S is the OS's available memory (frozen controller) or 13 GiB minus
measured wired memory (corrected controller), and C_j is the full predicted footprint of an in-flight request until its first token
and its decode growth afterwards. S already reflects the part of C_j that the request has materialised, so that part is counted
twice. This script reconstructs, at every recorded 4 Hz telemetry sample at which a request was waiting, why it waited:
  kcap     the concurrency cap (k = 3 requests in flight) was reached, so memory was not consulted;
  mem_old  the memory test refused it under the recorded (double-counting) accounting;
  mem_new  the memory test would still refuse it if the materialised memory (wired increase above the cell's idle level,
           capped at the outstanding prefill footprint) were credited back.
Usage: python3 analysis/controller_accounting_check.py RAW_DIR   (prints counts; writes results/controller_accounting_check.json)
"""
import glob, json, os, sys
import numpy as np, pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from umsched.policies import STACK, est_bytes
G = 2**30
class R:  # minimal request
    def __init__(s, d): s.model, s.n_prompt, s.n_gen = d["model"], d["n_prompt"], d.get("n_gen") or d["n_gen_done"]
def run(pat, kind):
    tot = dict(samples=0, kcap=0, mem_old=0, mem_new=0, freed=0); peak = []
    for c in sorted(glob.glob(pat)):
        h = pd.read_csv(c + "/host.csv"); rs = [r for r in json.load(open(c + "/results.json")) if r.get("t_arrival")]
        peak.append((os.path.basename(c)[:9], h.wired.max() / G)); t = h.t.to_numpy()
        run_ = [(r, R(r)) for r in rs if r.get("t_start") and r.get("t_first") and r.get("t_end")]
        idle = np.array([not any(r["t_start"] <= x <= r["t_end"] for r, _ in run_) for x in t])
        base = np.median(h.wired[idle]) if idle.sum() > 3 else h.wired.quantile(.05)
        for k, x in enumerate(t):
            fly = [(r, o) for r, o in run_ if r["t_start"] <= x <= r["t_end"]]; busy = {o.model for _, o in fly}
            q = {}
            for r, o in sorted(run_, key=lambda z: z[0]["t_arrival"]):
                if r["t_arrival"] <= x < r["t_start"] and o.model not in busy and o.model not in q: q[o.model] = o
            if not q: continue
            pre = sum(est_bytes(o, r.get("kv_bits") or 16) for r, o in fly if x < r["t_first"])
            dec = sum(o.n_gen * STACK[o.model].kv_bytes_per_token(r.get("kv_bits") or 16) for r, o in fly if x >= r["t_first"])
            mat = min(max(h.wired[k] - base, 0), pre)
            sig = h.avail[k] + 0.2 * G if kind == "frozen" else 13 * G - h.wired[k]
            for o in q.values():
                e = est_bytes(o, 8) if kind == "frozen" else 0.8 * est_bytes(o, 16)
                tot["samples"] += 1
                if len(fly) >= 3: tot["kcap"] += 1; continue
                old, new = e > sig - pre - dec, e > sig - pre - dec + mat
                tot["mem_old"] += old; tot["mem_new"] += new; tot["freed"] += old and not new
    return tot, peak
if __name__ == "__main__":
  RAW = sys.argv[1] if len(sys.argv) > 1 else "results/raw"
  OUT = {}
  for name, pat, kind in [("frozen controller, 4 GiB, 27.0.1", "exp03_heldout_hw/b4_*_pressure_aware_tuned", "frozen"),
                          ("corrected controller, 4 GiB, 27.2.1", "exp03_heldout_hw_pacorr/b4_*", "corr"),
                          ("corrected controller, 4 GiB, 27.3 (Amendment 57)", "exp03_heldout_hw_matched/b4_*_pa_corrected", "corr")]:
    if not glob.glob(os.path.join(RAW, pat)): continue
    t, p = run(os.path.join(RAW, pat), kind); OUT[name] = dict(t, max_wired_gib=round(max(x[1] for x in p), 2)); print(name, OUT[name])
  json.dump(OUT, open(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "controller_accounting_check.json"), "w"), indent=1, default=int)
