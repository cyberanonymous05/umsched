#!/bin/bash
# STATUS: NOT RUN. Three kernel panics occurred during this study (results/known_failures.json). Hardware stress runs were
# stopped. Before running this, read LIMITATIONS.md items 21-23: gate every cell on PREDICTED WIRED MEMORY via umsched/safety.py
# (ceiling 13 GiB on a 16 GiB machine), not on demand/capacity, and make sure your work is saved.
# Stack-level hardware confirmation of the 8-bit KV + prefill-chunk-256 recipe (PREREGISTRATION Amendment 10b/10c).
# SAFE configuration only: its predicted peak (2.09 GiB above weights at 16K) is BELOW the 16-bit case that has run at this ballast many times.
# NEVER run 8-bit KV with the default chunk (2048) at 16K here: that exact cell kernel-panicked this Mac (known_failures.json entry 2).
# Refuses to start unless the machine is idle, plugged in, and has >= 9 GiB available (the earlier runs had ~11 GiB).
set -e
cd "$(dirname "$0")/.."
./scripts/preflight.sh 9 || { echo "Preflight failed: quit apps, plug in power, then rerun. Nothing was started."; exit 1; }
export PYTHONPATH=.
.venv/bin/python -m experiments.exp01_cliff --models router,extractor,summarizer,reasoner --target reasoner --ballast 5 --ctx 8192,16384 \
  --gen 64 --reps 2 --cooldown 30 --swap-cap-gib 4 --kv-bits 8 --prefill-step 256 --tag recipe_kv8_s256
echo "Compare with the existing 16-bit cells: results/raw/exp01_recipe_fp16_* (wired_max in host.csv, swap, TTFT). Then run scripts/finalize.sh."
