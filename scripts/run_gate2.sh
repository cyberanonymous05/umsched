#!/bin/bash
# Gate 2 policy comparison. Phase 1 = tuning seeds 1-3 (tune thresholds here ONLY).
# Phase 2 = held-out seeds 11-15 (report these; do not tune on them).
# usage: scripts/run_gate2.sh tune|heldout <ballast-list> <load-list>
set -e
cd "$(dirname "$0")/.."
PHASE=${1:?tune|heldout}; BAL=${2:-0,1,2}; LOAD=${3:-1,2}
./scripts/preflight.sh 9 || { echo "Fix preflight first."; exit 1; }
[ "$PHASE" = tune ] && SEEDS=1,2,3 || SEEDS=11,12,13,14,15
export PYTHONPATH=.
.venv/bin/python -m experiments.exp03_policies \
  --policies unmanaged,fixedkv8,edf_cap2,window4096,static_partition,load_on_demand,pressure_aware \
  --trace azure_conv --rate 0.6 --ballast "$BAL" --load "$LOAD" --seeds "$SEEDS" --dur 120 --cooldown 30 --tag "gate2_$PHASE" \
  | tee "results/exp03_gate2_$PHASE.log"
RUN=$(grep '^OUT' "results/exp03_gate2_$PHASE.log" | awk '{print $2}')
.venv/bin/python analysis/policy_summary.py "$RUN" | tee "$RUN/summary.txt"
