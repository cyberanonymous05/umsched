#!/bin/bash
# Phase 4 (EXPLORATORY / POST-HOC, fresh seeds 21-25): wired-aware controller (pa_wired) + residency-budget sweep.
# Designed AFTER seeing partial held-out results for the frozen controller, therefore labelled exploratory and run on new seeds.
cd "$(dirname "$0")/.."
export PYTHONPATH=.
while pgrep -f "[p]ipeline_phase3.sh" >/dev/null; do sleep 20; done
echo "phase4 start $(date)" >> results/phase4.log
.venv/bin/python -m experiments.exp03_policies --policies unmanaged,pressure_aware_tuned,pa_wired,pa_wired_14,lod_3.6,lod_3.2,lod_2.8,lod_2.4 \
  --trace azure_conv --rate 0.6 --load 1 --ballast 4 --seeds 21,22,23,24,25 --dur 90 --cooldown 15 --victim-gib 2.0 --swap-cap-gib 4 \
  --out exp03_explore_b4 2>&1 | grep --line-buffered -E "^\[b|STOP|OUT|Traceback" >> results/phase4.log
.venv/bin/python -m experiments.exp03_policies --policies pa_wired,pa_wired_14 \
  --trace azure_conv --rate 0.6 --load 1 --ballast 5 --seeds 21,22,23 --dur 90 --cooldown 15 --victim-gib 2.0 --swap-cap-gib 4 \
  --out exp03_explore_b5 2>&1 | grep --line-buffered -E "^\[b|STOP|OUT|Traceback" >> results/phase4.log
echo "phase4 done $(date)" >> results/phase4.log
