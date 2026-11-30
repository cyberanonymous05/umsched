#!/bin/bash
# Checks the machine is fit for a memory-pressure sweep. Exit 0 = go, 1 = fix the listed items first.
# usage: scripts/preflight.sh [min_avail_gib=9]
MIN=${1:-9}
fail=0
avail=$(python3 - <<'PY'
import psutil; print(round(psutil.virtual_memory().available/2**30, 2))
PY
)
swap=$(python3 -c "import psutil; print(round(psutil.swap_memory().used/2**30,2))")
echo "available RAM : ${avail} GiB (need >= ${MIN})"
echo "swap in use   : ${swap} GiB (need < 0.5)"
awk -v a="$avail" -v m="$MIN" 'BEGIN{exit !(a+0 < m+0)}' && { echo "  FAIL: too little free RAM -> quit apps"; fail=1; }
awk -v s="$swap" 'BEGIN{exit !(s+0 >= 0.5)}' && { echo "  FAIL: swap already in use -> quit apps / reboot"; fail=1; }
pw=$(pmset -g batt | head -1)
echo "power         : $pw"
echo "$pw" | grep -q "AC Power" || { echo "  FAIL: not on AC power"; fail=1; }
lp=$(pmset -g | awk '/lowpowermode/{print $2}')
echo "low power mode: ${lp:-0}"
[ "${lp:-0}" = "1" ] && { echo "  FAIL: disable Low Power Mode"; fail=1; }
echo "thermal       : $(pmset -g therm | head -1)"
echo "pressure level: $(sysctl -n kern.memorystatus_vm_pressure_level) (1=normal)"
echo "free disk     : $(df -h "$HOME" | tail -1 | awk '{print $4}') (need > 30G)"
echo "top memory users (quit the big ones):"
ps -Ao rss,comm | sort -rn | head -8 | awk '{printf "  %6.2f GiB  %s\n", $1/1048576, $2}'
[ $fail -eq 0 ] && echo "PREFLIGHT OK" || echo "PREFLIGHT FAILED"
exit $fail
