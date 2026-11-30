#!/bin/bash
# Amendments 45c, 47 (no ballast anywhere; single-model or unmanaged chain). Waits for exp22, then runs calibration and the long traces one after another.
cd "$(dirname "$0")/.."
export PYTHONPATH=.
L=results/revision4.log; PY=.venv/bin/python
echo "revision4 start $(date) $(sw_vers -buildVersion)" >> $L
while pgrep -f "[e]xperiments.exp22_codebook_rotation" >/dev/null; do sleep 10; done
echo "exp22 finished $(date)" >> $L
while ! grep -q DL_DONE results/download3.log; do sleep 10; done
for pair in "router models/Qwen3-0.6B-4bit" "extractor models/Llama-3.2-1B-Instruct-4bit" "summarizer models/Qwen3-1.7B-4bit" "reasoner models/Qwen3-4B-4bit" "qwen25_1p5b models/Qwen2.5-1.5B-Instruct-4bit" "gemma2_2b models/gemma-2-2b-it-4bit"; do
  set -- $pair
  [ -s results/exp23/$1.csv ] || caffeinate -i $PY scripts/guarded_run.py 12 $PY -m experiments.exp23_calibration $1 $2 >> results/exp23.log 2>&1
done
echo "exp23 done $(date)" >> $L
sleep 120
$PY scripts/power_thermal_logger.py results/exp24_constant_power.csv 5 & A=$!
caffeinate -ims $PY scripts/guarded_run.py 12 $PY -m experiments.exp24_sustained 3600 > results/exp24_constant.log 2>&1
kill $A
echo "exp24a done $(date)" >> $L
sleep 300
$PY scripts/power_thermal_logger.py results/exp24_chain_power.csv 5 & A=$!
caffeinate -ims $PY -m experiments.exp16_chains --policies unmanaged --seeds 1 --dur 5400 --tag long90 --wired-abort-gib 13 > results/exp24_chain.log 2>&1
kill $A
echo "revision4 ALL DONE $(date) $(sw_vers -buildVersion)" >> $L
