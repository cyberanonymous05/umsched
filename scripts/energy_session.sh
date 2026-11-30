#!/bin/bash
# Energy/thermal session (Amendment 36). Run AFTER the user has started powermetrics in another terminal (needs sudo):
#   sudo powermetrics --samplers cpu_power,gpu_power,ane_power,thermal -i 1000 -n 1000 -o "<repo>/results/powermetrics_session.txt"
# Phases (wall-clock seconds are written to results/energy_phases.txt): 90 s idle, one 240 s chain cell unmanaged, one edf_cap2 (same seed and trace), 90 s idle.
cd "$(dirname "$0")/.."
export PYTHONPATH=.
P=results/energy_phases.txt; : > $P
mark() { echo "$1 $(date +%s) $(date '+%Y-%m-%d %H:%M:%S')" >> $P; }
mark idle_start; sleep 90; mark idle_end
mark unmanaged_start
.venv/bin/python -m experiments.exp16_chains --policies unmanaged --seeds 1 --chain-rate 0.08 --dur 240 --cooldown 5 --tag energy_unmanaged > results/energy_unmanaged.log 2>&1
mark unmanaged_end; sleep 20
mark edf_start
.venv/bin/python -m experiments.exp16_chains --policies edf_cap2 --seeds 1 --chain-rate 0.08 --dur 240 --cooldown 5 --tag energy_edf > results/energy_edf.log 2>&1
mark edf_end; sleep 20
mark idle2_start; sleep 90; mark idle2_end
echo done
