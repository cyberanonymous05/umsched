"""Gate before Study B: the foreground probe and pulse must actually work on this machine (idle, no stack)."""
import csv, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import numpy as np
from umsched.fgapp import ChromeProbe, Pulse, CHROME

root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
work = os.path.join(root, "results", "tmp", "smoke"); os.makedirs(work, exist_ok=True)
probe = ChromeProbe(os.path.join(work, "probe.csv"), os.path.join(work, "pyapp"), period_s=0.5, kind="pyapp")
probe.start(); time.sleep(20); probe.stop()
rows = list(csv.DictReader(open(os.path.join(work, "probe.csv"))))
ok = [float(r["wall_s"]) for r in rows if r["ok"] == "1"]
print(f"pyapp probe: {len(rows)} launches, {len(ok)} ok, median {np.median(ok):.2f}s p95 {np.percentile(ok, 95):.2f}s")
assert len(ok) >= 5 and len(ok) >= 0.95 * len(rows) and np.median(ok) < 10, "probe not working or flaky"
import psutil
before = psutil.virtual_memory().available / 2**30
p = Pulse(2.0, os.path.join(work, "pulse.csv")).start()
time.sleep(26)          # schedule starts OFF for 20 s, then ON
mid = psutil.virtual_memory().available / 2**30
p.stop()
print(f"pulse: avail {before:.2f} -> {mid:.2f} GiB while ON (expect ~2 GiB drop)")
assert before - mid > 0.8, "pulse did not allocate"
print("STUDYB SMOKE OK")
