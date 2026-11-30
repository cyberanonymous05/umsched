"""Log system thermal state every 5 s to the file given as argv[1] until killed (Amendment 43). No sudo needed."""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from umsched import sysmon
with open(sys.argv[1], "w") as f:
    while True:
        f.write(f"{time.time():.0f},{sysmon.thermal_state()}\n"); f.flush(); time.sleep(5)
