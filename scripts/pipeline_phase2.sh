#!/bin/bash
# Phase 2 (after escalation + quality suite): uncensored cliff cells, then Gate 1b + victim probe.
cd "$(dirname "$0")/.."
export PYTHONPATH=.
while pgrep -f "[c]hain_quality.sh" >/dev/null || pgrep -f "[q]uality_suite.sh" >/dev/null || pgrep -f "[e]scalate_gate1" >/dev/null || pgrep -f "[e]xperiments.exp01_cliff" >/dev/null; do sleep 10; done
echo "phase2 start $(date)" > results/phase2.log
# uncensored: bigger swap allowance (delta over baseline), same everything else
.venv/bin/python -m experiments.exp01_cliff --models router,extractor,summarizer,reasoner --target reasoner \
  --ballast 5,6,7 --ctx 8192,16384 --gen 64 --reps 2 --cooldown 45 --swap-cap-gib 8 --tag cliff_uncensored >> results/phase2.log 2>&1
echo "uncensored done $(date)" >> results/phase2.log
./scripts/run_gate1b.sh 0,5,6 1,2 >> results/phase2.log 2>&1
echo "gate1b done $(date)" >> results/phase2.log
