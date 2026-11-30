#!/bin/bash
# Phase 6: GPU micro-experiments that must not overlap the hardware sweeps: (a) KV-8bit memory behaviour, (b) MMLU accuracy under 8-bit KV.
cd "$(dirname "$0")/.."
export PYTHONPATH=.
while pgrep -f "[p]ipeline_phase4.sh" >/dev/null || pgrep -f "[p]ipeline_phase5.sh" >/dev/null; do sleep 20; done
echo "phase6 start $(date)" >> results/phase6.log
.venv/bin/python -m experiments.exp06_kv_memory 2>&1 | grep -E "ctx=|OUT|Traceback|Error" >> results/phase6.log
if [ -f experiments/exp07_mmlu_kv.py ]; then
  .venv/bin/python -m experiments.exp07_mmlu_kv 2>&1 | grep -E "acc|OUT|Traceback|Error" >> results/phase6.log
fi
echo "phase6 done $(date)" >> results/phase6.log
