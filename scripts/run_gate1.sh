#!/bin/bash
# Gate 1 sweep (PREREGISTRATION.md). Runs ONLY after a passing preflight. Aborts a cell on swap > 3 GiB.
# usage: scripts/run_gate1.sh
set -e
cd "$(dirname "$0")/.."
./scripts/preflight.sh 9 || { echo "Fix preflight first."; exit 1; }
export PYTHONPATH=.
.venv/bin/python -m experiments.exp01_cliff --models router,extractor,summarizer,reasoner --target reasoner \
  --ballast 0,1,2,3 --ctx 2048,8192,16384 --gen 64 --reps 3 --cooldown 30 --tag gate1 | tee results/exp01_gate1.log
RUN=$(grep '^OUT' results/exp01_gate1.log | awk '{print $2}')
.venv/bin/python analysis/gate.py "$RUN" | tee "$RUN/gate1.txt"
echo "Done. Read $RUN/gate1.txt before running anything else."
