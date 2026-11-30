#!/bin/bash
# Amendment 50 (controller rerun with the repaired pressure reader; MEMORY PRESSURE, no wired ballast). Start only after the user confirms saved work, with the argument "saved".
# Preflight, exp26 under caffeinate, and always: our Chrome instance, ballast and workers are removed.
cd "$(dirname "$0")/.."
[ "$1" = "saved" ] || { echo "refusing: pass 'saved' after the user confirms that work is saved"; exit 4; }
export PYTHONPATH=.
L=results/revision6.log; PY=.venv/bin/python
echo "revision6 start $(date)" >> $L
$PY - >> $L 2>&1 <<'P'
import sys, shutil, time; sys.path.insert(0, ".")
from umsched import sysmon
b, p, w = sysmon.os_build(), sysmon.power_state(), sysmon.wired_bytes_fast() / 2**30; free = shutil.disk_usage("/").free / 2**30
lv = [sysmon.pressure_level(), (time.sleep(1), sysmon.pressure_level())[1]]; av = sysmon.available_bytes() / 2**30
ok = b["build"] == "26B131" and p["source"] == "AC Power" and p["lowpowermode"] == 0 and 0 < w < 5 and free > 20 and sysmon.swap_used_bytes() / 2**30 < 6 and sysmon.notify_state() == 0 and lv == [1, 1]
print("preflight", "OK" if ok else "REFUSED", b, p, f"wired {w:.2f} GiB, available {av:.2f} GiB, free disk {free:.0f} GiB, swap {sysmon.swap_used_bytes() / 2**30:.2f} GiB, thermal {sysmon.notify_state()}, pressure {lv}"); sys.exit(0 if ok else 3)
P
if [ $? -eq 0 ]; then
  $PY scripts/power_thermal_logger.py results/exp26_power.csv 5 & A=$!
  caffeinate -ims $PY -m experiments.exp26_controller_rerun --i-saved-my-work --phases ABCD > results/exp26.log 2>&1
  echo "exp26 exit $?" >> $L
  kill $A
fi
pkill -f "user-data-dir=.*umsched_chrome_"; pkill -f "umsched.ballast"; rm -rf "${TMPDIR:-/tmp}"/umsched_chrome_* 2>/dev/null
echo "revision6 DONE $(date) $(sw_vers -buildVersion)" >> $L
