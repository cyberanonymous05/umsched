#!/bin/bash
# Phase 3: held-out hardware evaluation (controller frozen: results/selected_variant.frozen.json), then safety demo, then quality suite.
# Resumable: exp03 skips finished cells (--out is fixed); re-run this script after any interruption/reboot.
cd "$(dirname "$0")/.."
export PYTHONPATH=.
while pgrep -f "[r]un_gate1b.sh" >/dev/null || pgrep -f "[e]xperiments.exp03_policies" >/dev/null; do sleep 10; done
cp -n results/selected_variant.frozen.json results/selected_variant.json 2>/dev/null; cp results/selected_variant.frozen.json results/selected_variant.json
echo "phase3 start $(date)" >> results/phase3.log
ALL=unmanaged,fixedkv8,edf_cap2,window4096,static_partition,load_on_demand,pressure_aware,pressure_aware_tuned
# A: all policies, memory-safe ballast, compute-bound loads (0.6 and 0.9 req/s), victim probe on
.venv/bin/python -m experiments.exp03_policies --policies $ALL --trace azure_conv --rate 0.6 --load 1,1.5 --ballast 4 \
  --seeds 11,12,13,14,15 --dur 90 --cooldown 15 --victim-gib 2.0 --swap-cap-gib 4 --out exp03_heldout_hw 2>&1 | grep --line-buffered -E "^\[|STOP|OUT|Traceback" >> results/phase3.log
echo "A done $(date)" >> results/phase3.log
# B: admission-controlled policies only at ballast 5 (safety demonstration; unmanaged is NOT run here, see Amendment 3)
.venv/bin/python -m experiments.exp03_policies --policies edf_cap2,pressure_aware_tuned --trace azure_conv --rate 0.6 --load 1 --ballast 5 \
  --seeds 11,12,13,14,15 --dur 90 --cooldown 15 --victim-gib 2.0 --swap-cap-gib 4 --out exp03_heldout_hw_b5 2>&1 | grep --line-buffered -E "^\[|STOP|OUT|Traceback" >> results/phase3.log
echo "B done $(date)" >> results/phase3.log
./scripts/quality_suite.sh >> results/quality_suite_full.log 2>&1
echo "quality done $(date)" >> results/phase3.log
