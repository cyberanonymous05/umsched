#!/bin/bash
# Gate 1b (concurrent load, unmanaged) + exploratory victim-interference probe. Resumable (fixed --out).
# usage: scripts/run_gate1b.sh "<ballast list>" "<load list>"
cd "$(dirname "$0")/.."
BAL=${1:-0,4,6}; LOAD=${2:-1,2}
export PYTHONPATH=.
.venv/bin/python -m experiments.exp03_policies --policies idle,unmanaged --trace azure_conv --rate 0.6 \
  --ballast "$BAL" --load "$LOAD" --seeds 1 --dur 90 --cooldown 20 --victim-gib 2.0 --out exp03_gate1b \
  --swap-cap-gib 4 2>&1 | grep -v -E "Fetching|transformers|Warning"
RUN=results/raw/exp03_gate1b
.venv/bin/python analysis/policy_summary.py "$RUN" | tail -20
