#!/bin/bash
# wait for the degraded Gate 1 sweep to end, then escalate ballast until a cliff appears
cd "$(dirname "$0")/.."
while pgrep -f "[e]xperiments.exp01_cliff" >/dev/null; do sleep 5; done
export PYTHONPATH=.
.venv/bin/python -m experiments.escalate_gate1 --levels 3,4,5,6,7 --max-ballast 7 --prior "exp01_gate1_degraded_*" --tag esc > results/escalate.log 2>&1
echo "chain done $(date)" >> results/escalate.log
