#!/bin/bash
# Amendment 51 (memory bandwidth, no ballast). Usage: bash scripts/pipeline_revision7.sh
cd "$(dirname "$0")/.."
export PYTHONPATH=.
PY=.venv/bin/python; L=results/revision7.log
echo "revision7 start $(date) $(sw_vers -buildVersion)" >> $L
pmset -g batt | head -1 >> $L
$PY scripts/power_thermal_logger.py results/exp27_power.csv 5 & A=$!
caffeinate -ims $PY scripts/guarded_run.py 13 $PY -m experiments.exp27_membw > results/exp27.log 2>&1
echo "exp27 exit $?" >> $L
kill $A
echo "revision7 DONE $(date)" >> $L
