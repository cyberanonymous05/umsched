#!/bin/bash
# After Study B + final report: KV8 prefill-chunk experiment, then regenerate the report.
cd "$(dirname "$0")/.."
export PYTHONPATH=.
while pgrep -f "[p]ipeline_studyB.sh" >/dev/null || pgrep -f "[p]ipeline_final.sh" >/dev/null || pgrep -f "[e]xperiments.exp0" >/dev/null; do sleep 30; done
echo "kv8 start $(date)" >> results/kv8.log
.venv/bin/python -m experiments.exp08_kv8_prefill 2>&1 | grep -E "ctx=|OUT|Traceback|Error" >> results/kv8.log
echo "kv8 done $(date)" >> results/kv8.log
./scripts/finalize.sh >> results/kv8.log 2>&1
echo "kv8 finalized $(date)" >> results/kv8.log
