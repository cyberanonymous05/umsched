#!/bin/bash
# STATUS: NOT RUN. Three kernel panics occurred during this study (results/known_failures.json). Hardware stress runs were
# stopped. Before running this, read LIMITATIONS.md items 21-23: gate every cell on PREDICTED WIRED MEMORY via umsched/safety.py
# (ceiling 13 GiB on a 16 GiB machine), not on demand/capacity, and make sure your work is saved.
# Validity check for the device-emulation method (LIMITATIONS item 1): does a wired ballast behave like a swappable one?
# Wired pages cannot be compressed or swapped, so wired ballast is HARSHER than a real smaller machine. This runs the same
# single-target sweep in both modes at levels already survived many times in wired mode, so the swappable run is strictly safer.
# Gated on preflight; nothing starts unless the machine is idle, plugged in and has >= 9 GiB available.
set -e
cd "$(dirname "$0")/.."
./scripts/preflight.sh 9 || { echo "Preflight failed: quit apps, plug in power, rerun. Nothing was started."; exit 1; }
export PYTHONPATH=.
for MODE in wired swappable; do
  .venv/bin/python -m experiments.exp01_cliff --models router,extractor,summarizer,reasoner --target reasoner \
    --ballast 3,4,5 --ctx 8192,16384 --gen 64 --reps 2 --cooldown 30 --swap-cap-gib 4 --ballast-mode $MODE --tag validity_$MODE
done
.venv/bin/python analysis/ballast_validity.py
