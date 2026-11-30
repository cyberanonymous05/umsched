#!/bin/bash
cd "$(dirname "$0")/.."
while pgrep -f "[c]hain_after_gate1.sh" >/dev/null || pgrep -f "[e]xperiments.exp01_cliff" >/dev/null || pgrep -f "[e]scalate_gate1" >/dev/null; do sleep 10; done
./scripts/quality_suite.sh > results/quality_suite.log 2>&1
