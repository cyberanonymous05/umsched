#!/bin/bash
# Amendment 52 (low-power mode, no ballast). Usage: bash scripts/pipeline_revision8.sh lpm|switch|normal. The user switches the mode; this script never does.
cd "$(dirname "$0")/.."
export PYTHONPATH=.
PY=.venv/bin/python; L=results/revision8.log; S=$1
echo "revision8 $S start $(date) $(sw_vers -buildVersion) $(pmset -g | grep lowpowermode | tr -s ' ')" >> $L
case $S in lpm) A="stage lpm 1";; normal) A="stage normal 0";; switch) A="switch";; *) exit 2;; esac
$PY scripts/power_thermal_logger.py results/exp28_power_$S.csv 5 & B=$!
caffeinate -ims $PY scripts/guarded_run.py 13 $PY -m experiments.exp28_lowpower $A > results/exp28_$S.log 2>&1
echo "exp28 $S exit $?" >> $L
kill $B
echo "revision8 $S DONE $(date) $(pmset -g | grep lowpowermode | tr -s ' ')" >> $L
