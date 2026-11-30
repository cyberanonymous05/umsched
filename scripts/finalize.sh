#!/bin/bash
# Regenerate every table/figure/summary from raw results. Safe to run at any time; missing inputs are skipped.
cd "$(dirname "$0")/.."
export PYTHONPATH=.
PY=.venv/bin/python
run() { echo ">> $*"; "$@" 2>&1 | grep -v -E "RuntimeWarning|_nanquantile|Fetching|transformers" | tail -${TAILN:-6}; }
for R in exp03_heldout_hw exp03_heldout_hw_b5 exp03_heldout_hw_fixwin exp03_explore_b4 exp03_explore_b5 exp03_gate1b; do
  [ -d results/raw/$R ] && run $PY analysis/policy_summary.py results/raw/$R
done
[ -f results/raw/exp03_heldout_hw_fixwin/cells.csv ] && run $PY analysis/merge_fixwin.py
for R in exp03_heldout_hw exp03_heldout_hw_merged exp03_explore_b4; do
  if [ -f results/raw/$R/cells.csv ]; then
    run $PY analysis/victim_pareto.py results/raw/$R
  fi
done
[ -f results/raw/exp03_studyB_tune/cells.csv ] || true
for R in exp03_studyB_tune exp03_studyB_heldout; do [ -d results/raw/$R ] && run $PY analysis/policy_summary.py results/raw/$R; done
[ -f results/raw/exp03_studyB_heldout/cells.csv ] && TAILN=40 run $PY analysis/studyB_report.py results/raw/exp03_studyB_heldout
run $PY analysis/footprint_predictor.py
run $PY analysis/fit_overcommit.py "exp01_gate1_degraded_*" "exp01_esc_b3_*" "exp01_esc_b4_*" "exp01_esc_b5_*" "exp01_cliff_uncensored_*"
run $PY analysis/quality_table.py
for S in results/sim_heldout_conv_r0.45.csv results/sim_heldout_code_r0.45.csv results/sim_explore_conv_r0.45.csv; do
  [ -f $S ] && run $PY analysis/sim_summary.py $S
done
run $PY analysis/pooled_shielding.py
run $PY analysis/kv_noninferiority.py
[ -f results/exp09b_window_rootcause.csv ] && run $PY analysis/window_rootcause.py
run $PY analysis/gate_validation.py
[ -f results/exp13_llamacpp.csv ] && run $PY analysis/llamacpp_summary.py
run $PY scripts/record_device_info.py
run $PY analysis/paper_numbers.py
run $PY analysis/final_report.py
echo "finalize done"
