#!/bin/bash
# After Study B: hardware knob self-check, then regenerate every table/figure and the summary.
cd "$(dirname "$0")/.."
export PYTHONPATH=.
while pgrep -f "[p]ipeline_studyB.sh" >/dev/null || pgrep -f "[p]ipeline_phase[3456].sh" >/dev/null || pgrep -f "[e]xperiments.exp0" >/dev/null; do sleep 30; done
echo "final start $(date)" >> results/final.log
.venv/bin/python -m experiments.selfcheck_knobs >> results/final.log 2>&1
./scripts/finalize.sh >> results/final.log 2>&1
echo "final done $(date)" >> results/final.log
