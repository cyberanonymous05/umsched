#!/bin/bash
# Amendments 40-43: sequential, safe runs (no wired ballast). Resumable per step. Usage: bash scripts/pipeline_revision3.sh
cd "$(dirname "$0")/.."
export PYTHONPATH=.
L=results/revision3.log
echo "revision3 start $(date)" >> $L
# 40: quantizer families (quality only)
[ -s results/exp21_quantizer_families.csv ] || .venv/bin/python -m experiments.exp21_quantizer_families > results/exp21.log 2>&1
echo "exp21 done $(date)" >> $L
# 43: sustained run + thermal log
if ! ls results/raw/exp16_sustained_* >/dev/null 2>&1; then
  .venv/bin/python scripts/thermal_logger.py results/thermal_sustained.csv & TL=$!
  .venv/bin/python -m experiments.exp16_chains --policies unmanaged --seeds 1 --dur 1500 --tag sustained --wired-abort-gib 13.5 >> results/exp16_sustained.log 2>&1
  kill $TL 2>/dev/null
fi
echo "sustained done $(date)" >> $L
sleep 60
# 41: chain under swappable ballast
.venv/bin/python -m experiments.exp16_chains --policies unmanaged,edf_cap2,pressure_aware_tuned --seeds 1,2,3,4,5 --dur 240 --ballast 6 --ballast-mode swappable_incompressible --swap-cap-gib 10 --wired-abort-gib 13.5 --tag chainswap >> results/exp16_chainswap.log 2>&1
echo "chainswap done $(date)" >> $L
sleep 60
# 42: eight policies under swappable ballast
ALL=unmanaged,fixedkv8,edf_cap2,window4096,static_partition,load_on_demand,pressure_aware,pressure_aware_tuned
.venv/bin/python -m experiments.exp03_policies --policies $ALL --trace azure_conv --rate 0.6 --load 1 --ballast 6 --ballast-mode swappable_incompressible \
  --seeds 11,12,13,14,15 --dur 90 --cooldown 15 --victim-gib 2.0 --swap-cap-gib 10 --wired-abort-gib 13.5 --out exp03_swapballast 2>&1 | grep --line-buffered -E "^\[|STOP|OUT|Traceback" >> results/exp03_swapballast.log
echo "swapballast done $(date)" >> $L
echo "ALL DONE $(date)" >> $L
