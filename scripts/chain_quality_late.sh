#!/bin/bash
# run the full quality suite only after phase2 AND any later pipeline stage has finished
cd "$(dirname "$0")/.."
while pgrep -f "[p]ipeline_phase2.sh" >/dev/null || pgrep -f "[p]ipeline_phase3.sh" >/dev/null || pgrep -f "[e]xperiments.exp0[123]_" >/dev/null; do sleep 15; done
sleep 20
while pgrep -f "[p]ipeline_phase3.sh" >/dev/null; do sleep 15; done
./scripts/quality_suite.sh > results/quality_suite_full.log 2>&1
