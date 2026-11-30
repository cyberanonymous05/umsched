"""Log thermal pressure level (Darwin notification), power source and low-power mode every N s to argv[1] until killed (Amendments 44, 47). No sudo.
Columns: unix time, thermal pressure level (0 nominal .. 4 sleeping, -1 unavailable), NSProcessInfo thermal state (0 nominal .. 3 critical), power source, battery percent, lowpowermode."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from umsched import sysmon
period = float(sys.argv[2]) if len(sys.argv) > 2 else 5.0
with open(sys.argv[1], "w") as f:
    f.write("t,thermal_level,ns_thermal_state,source,battery_pct,lowpowermode\n")
    while True:
        p = sysmon.power_state(); f.write(f"{time.time():.1f},{sysmon.notify_state()},{sysmon.ns_thermal_state()},{p['source']},{p['battery_pct']},{p['lowpowermode']}\n"); f.flush(); time.sleep(period)
