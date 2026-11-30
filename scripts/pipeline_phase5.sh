#!/bin/bash
# Phase 5: rerun the two window-type baselines after fixing the silently-ignored max_kv_size (Llama extractor).
# Original cells in exp03_heldout_hw are KEPT; new cells go to exp03_heldout_hw_fixwin and supersede them for window4096 / static_partition.
cd "$(dirname "$0")/.."
export PYTHONPATH=.
while pgrep -f "[p]ipeline_phase4.sh" >/dev/null; do sleep 20; done
echo "phase5 start $(date)" >> results/phase5.log
for w in 2048 4096; do
  .venv/bin/python -m experiments.exp04_quality --model extractor --bits 16 --ctx 8192 --score 64 --windows 20 --max-kv $w --tag suitefix_win${w}_extractor 2>&1 | grep -E "mean_nll|OUT" >> results/phase5.log
done
.venv/bin/python -m experiments.exp03_policies --policies window4096,static_partition --trace azure_conv --rate 0.6 --load 1,1.5 --ballast 4 \
  --seeds 11,12,13,14,15 --dur 90 --cooldown 15 --victim-gib 2.0 --swap-cap-gib 4 --out exp03_heldout_hw_fixwin 2>&1 \
  | grep --line-buffered -E "^\[b|STOP|OUT|Traceback" >> results/phase5.log
echo "phase5 done $(date)" >> results/phase5.log
