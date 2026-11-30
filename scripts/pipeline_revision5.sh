#!/bin/bash
# Amendment 48 (real browser; memory-pressure run, user confirmed saved work on 2026-11-25). Waits for pipeline_revision4, checks the machine, runs exp25, and always removes our own Chrome instance.
cd "$(dirname "$0")/.."
export PYTHONPATH=.
L=results/revision5.log; PY=.venv/bin/python
echo "revision5 queued $(date)" >> $L
while pgrep -f "[p]ipeline_revision4.sh" >/dev/null; do sleep 20; done
sleep 300
$PY - >> $L 2>&1 <<'P'
import sys, shutil; sys.path.insert(0, ".")
from umsched import sysmon
b, p, w = sysmon.os_build(), sysmon.power_state(), sysmon.wired_bytes_fast() / 2**30; free = shutil.disk_usage("/").free / 2**30
ok = b["build"] == "26B131" and p["source"] == "AC Power" and p["lowpowermode"] == 0 and w < 5 and free > 20 and sysmon.swap_used_bytes() / 2**30 < 6 and sysmon.notify_state() == 0
print("preflight", "OK" if ok else "REFUSED", b, p, f"wired {w:.2f} GiB, free disk {free:.0f} GiB, swap {sysmon.swap_used_bytes() / 2**30:.2f} GiB, thermal {sysmon.notify_state()}"); sys.exit(0 if ok else 3)
P
if [ $? -eq 0 ]; then
  $PY scripts/power_thermal_logger.py results/exp25_power.csv 5 & A=$!
  caffeinate -ims $PY -m experiments.exp25_browser --i-saved-my-work > results/exp25.log 2>&1
  kill $A
fi
pkill -f "user-data-dir=.*umsched_chrome_" ; rm -rf "${TMPDIR:-/tmp}"/umsched_chrome_* 2>/dev/null
echo "revision5 DONE $(date) $(sw_vers -buildVersion)" >> $L
