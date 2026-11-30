"""Exp 25 -- a real browser next to the concurrent stack (PREREGISTRATION Amendment 48). MEMORY PRESSURE: needs the user's go-ahead with work saved (--i-saved-my-work).
Per seed: the three policies without, then with, the browser (order alternates by seed). exp03 cells, ballast 0, Azure trace 0.6 requests/s, 90 s, wired guard 13 GiB, swap cap 10 GiB."""
import argparse, csv, glob, json, os, subprocess, sys, threading, time
from umsched import sysmon
from umsched.browser import Browser
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ap = argparse.ArgumentParser(); ap.add_argument("--i-saved-my-work", action="store_true"); ap.add_argument("--seeds", default="11,12,13,14,15"); ap.add_argument("--pages", type=int, default=12); ap.add_argument("--mb", type=int, default=250)
a = ap.parse_args()
if not a.i_saved_my_work: sys.exit("refusing to start: memory-pressure run, needs --i-saved-my-work after the user confirms")

def check_stop():
    """After every exp03 call: a wired-guard trip ends the whole experiment (exp03 only ends its own sweep); three aborts of any kind also end it."""
    ab = [json.load(open(m)) for m in glob.glob(os.path.join(ROOT, "results", "raw", "exp25_browser_*", "*", "meta.json"))]; ab = [m for m in ab if m.get("aborted")]
    if any(str(m.get("abort_reason", "")).startswith("wired") for m in ab): print("STOP: wired guard tripped, ending the experiment", flush=True); return True
    if len(ab) >= 3: print("STOP: three aborted cells, ending the experiment", flush=True); return True
    return False

def cells(seed, cond):
    subprocess.run([sys.executable, "-m", "experiments.exp03_policies", "--policies", "unmanaged,edf_cap2,pressure_aware_tuned", "--trace", "azure_conv", "--rate", "0.6", "--load", "1", "--ballast", "0", "--seeds", str(seed),
                    "--dur", "90", "--cooldown", "15", "--swap-cap-gib", "10", "--wired-abort-gib", "13", "--out", f"exp25_browser_{cond}"], cwd=ROOT, check=False)
    return check_stop()

with open(os.path.join(ROOT, "results", "exp25_browser_mem.csv"), "a", newline="") as f:
    w = csv.writer(f)
    for i, s in enumerate(int(x) for x in a.seeds.split(",")):
        for cond in (("off", "on") if i % 2 == 0 else ("on", "off")):
            if cond == "off":
                if cells(s, cond): sys.exit(2)
                continue
            with Browser(a.pages, a.mb) as b:
                ok = b.wait_ready(); print(f"seed {s} browser ready={ok} mem={b.mem_gib():.2f} GiB wired={sysmon.wired_bytes_fast() / 2 ** 30:.2f}", flush=True)
                if not ok: print("browser not ready; skipping this condition", flush=True); continue
                stop = threading.Event()
                def log():
                    while not stop.wait(2): w.writerow([s, round(time.time(), 1), round(b.mem_gib(), 3), round(sysmon.swap_used_bytes() / 2 ** 30, 3)]); f.flush()
                th = threading.Thread(target=log, daemon=True); th.start(); halt = cells(s, cond); stop.set(); th.join()
                if halt: sys.exit(2)
print("OUT", flush=True)
