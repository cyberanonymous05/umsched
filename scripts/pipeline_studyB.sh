#!/bin/bash
# Study B (PREREGISTRATION Amendments 8/8b): adaptive residency vs episodic foreground memory demand, real Chrome probe.
# Order: smoke -> tuning (seeds 1-3) -> select/freeze -> held-out (seeds 31-38 x loads 0.45, 0.3). Resumable (fixed --out dirs).
cd "$(dirname "$0")/.."
export PYTHONPATH=.
PY=.venv/bin/python
while pgrep -f "[p]ipeline_phase[3456].sh" >/dev/null || pgrep -f "[e]xperiments.exp0" >/dev/null; do sleep 20; done
echo "studyB start $(date)" >> results/studyB.log
$PY scripts/studyB_smoke.py >> results/studyB.log 2>&1 || { echo "studyB: SMOKE FAILED $(date)" >> results/studyB.log; exit 1; }
COMMON="--trace azure_conv --ballast 3 --dur 120 --cooldown 15 --pulse-gib 4 --probe pyapp --swap-cap-gib 5"
$PY -m experiments.exp03_policies --policies unmanaged,ar_b2.8_x10,ar_b2.8_x30,ar_b3.2_x10,ar_b3.2_x30,ar_b3.6_x10,ar_b3.6_x30 \
   --rate 0.45 --load 1 --seeds 1,2,3 $COMMON --out exp03_studyB_tune 2>&1 | grep --line-buffered -E "^\[b|STOP|OUT|Traceback" >> results/studyB.log
$PY analysis/policy_summary.py results/raw/exp03_studyB_tune > /dev/null 2>&1
$PY analysis/select_ar.py results/raw/exp03_studyB_tune >> results/studyB.log 2>&1
if [ -f results/studyB_no_qualifier.flag ]; then echo "studyB: NO QUALIFIER -> held-out AR skipped $(date)" >> results/studyB.log; echo "studyB done $(date)" >> results/studyB.log; exit 0; fi
cp results/selected_variant_ar.frozen.json results/selected_variant_ar.frozen.sha_record.json
shasum -a 256 results/selected_variant_ar.frozen.json | cut -c1-16 >> results/studyB.log
for LOAD in 1 0.666667; do   # 0.45 and 0.30 req/s (rate 0.45 x multiplier)
  $PY -m experiments.exp03_policies --policies unmanaged,lod_3.6,ar_tuned,ar_tuned_kv8 --rate 0.45 --load $LOAD --seeds 31,32,33,34,35,36,37,38 \
     $COMMON --out exp03_studyB_heldout 2>&1 | grep --line-buffered -E "^\[b|STOP|OUT|Traceback" >> results/studyB.log
done
$PY -m experiments.exp03_policies --policies idle --rate 0.45 --load 1 --seeds 31,32,33,34 $COMMON --out exp03_studyB_heldout 2>&1 \
   | grep --line-buffered -E "^\[b|STOP|OUT|Traceback" >> results/studyB.log
echo "studyB done $(date)" >> results/studyB.log
