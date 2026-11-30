#!/bin/bash
# Quality cost of the memory-saving knobs, all four models. Light on memory (one model at a time).
cd "$(dirname "$0")/.."
export PYTHONPATH=.
for m in router extractor summarizer reasoner; do
  # KV precision: 16 vs 8 vs 4 bit at two context lengths (20 windows each)
  .venv/bin/python -m experiments.exp04_quality --model $m --bits 16,8,4 --ctx 2048,8192 --score 64 --windows 20 --tag suite_prec_$m 2>&1 | grep -E "mean_nll|OUT"
  # Rotating-window KV (StreamingLLM-style baselines) at ctx 8192
  for w in 2048 4096; do
    .venv/bin/python -m experiments.exp04_quality --model $m --bits 16 --ctx 8192 --score 64 --windows 20 --max-kv $w --tag suite_win${w}_$m 2>&1 | grep -E "mean_nll|OUT"
  done
done
echo "QUALITY SUITE DONE"
