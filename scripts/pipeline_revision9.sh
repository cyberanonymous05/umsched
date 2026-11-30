#!/bin/bash
# Amendment 55 (sustained thermal load, no ballast). Usage: bash scripts/pipeline_revision9.sh
cd "$(dirname "$0")/.."
export PYTHONPATH=.
PY=.venv/bin/python; L=results/revision9.log
echo "revision9 start $(date) $(sw_vers -buildVersion) $(pmset -g | grep lowpowermode | tr -s ' ')" >> $L
$PY scripts/power_thermal_logger.py results/exp29_power.csv 5 & B=$!
caffeinate -ims $PY scripts/guarded_run.py 13 $PY -m experiments.exp29_thermal > results/exp29.log 2>&1
echo "exp29 exit $?" >> $L
kill $B
pkill -f "os.getppid(); os.nice(10)" 2>/dev/null
echo "revision9 DONE $(date)" >> $L
