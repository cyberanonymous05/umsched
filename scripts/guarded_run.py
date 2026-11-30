"""Run a command in its own process group and SIGKILL the group if system wired memory exceeds LIMIT GiB (10 Hz, Mach call, no subprocess). Usage: guarded_run.py LIMIT_GIB cmd args...
Exit code 97 means the guard fired."""
import os, signal, subprocess, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from umsched import sysmon
lim = float(sys.argv[1]) * 2 ** 30; p = subprocess.Popen(sys.argv[2:], start_new_session=True); peak = 0
while p.poll() is None:
    w = sysmon.wired_bytes_fast(); peak = max(peak, w)
    if w > lim:
        os.killpg(p.pid, signal.SIGKILL); p.wait(); print(f"GUARD wired {w / 2 ** 30:.2f} GiB above {sys.argv[1]}", flush=True); sys.exit(97)
    time.sleep(0.1)
print(f"guard ok, peak wired {peak / 2 ** 30:.2f} GiB, exit {p.returncode}", flush=True); sys.exit(p.returncode)
