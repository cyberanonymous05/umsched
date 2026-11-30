#!/bin/bash
# Replication kit for a SECOND Apple-silicon Mac (own or rented, e.g. a cloud Mac mini). See SECOND_DEVICE.md.
# Safety: every ballast cell is gated on PREDICTED WIRED MEMORY (umsched/safety.py, ceiling 13/16 of RAM); three kernel panics on the first
# machine all occurred at 93% of RAM wired (results/known_failures.json). Steps 4-5 use one model and no ballast.
# SAVE YOUR WORK FIRST on a personal machine: step 6 pushes it into heavy swapping.
# usage: scripts/second_device_kit.sh              (about 60-120 min)  -> results/device_bundle_<hostname>.tar.gz  (send that file back)
#        scripts/second_device_kit.sh --safe-only  mechanism + KV + window checks only: ONE model at a time, NO ballast, no memory stress
#                                                  (the mode for a borrowed or personal Mac; step 6 is the only step that stresses memory)
set -e
SAFE_ONLY=0; [ "$1" = "--safe-only" ] && SAFE_ONLY=1
cd "$(dirname "$0")/.."
export PYTHONPATH=.
[ -d .venv ] || { command -v uv >/dev/null || { echo "install uv first: brew install uv"; exit 1; }
  uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -r requirements.lock; }
PY=.venv/bin/python
echo "== 1/6 models and data"
for m in Qwen3-0.6B-4bit Llama-3.2-1B-Instruct-4bit Qwen3-1.7B-4bit Qwen3-4B-4bit; do
  [ -f models/$m/config.json ] || ./scripts/fetch_model.sh mlx-community/$m models/$m
done
[ -f results/data/wikitext103_test.txt ] || { mkdir -p results/data; $PY - <<'PYEOF'
from huggingface_hub import hf_hub_download
import pandas as pd
p = hf_hub_download("Salesforce/wikitext", "wikitext-103-raw-v1/test-00000-of-00001.parquet", repo_type="dataset", local_dir="results/data")
d = pd.read_parquet(p); open("results/data/wikitext103_test.txt", "w").write("\n".join(t for t in d["text"] if t.strip()))
PYEOF
}
H=$(hostname -s); OUT=results/second_device_$H; mkdir -p $OUT
$PY scripts/record_device_info.py > /dev/null && cp results/device_info.json $OUT/
system_profiler SPHardwareDataType | head -20 > $OUT/hardware.txt
echo "== 2/6 preflight (quit heavy apps, plug in power)"
./scripts/preflight.sh 4 || echo "preflight warnings above; continuing is your call (Ctrl-C to stop)"; sleep 5
echo "== 3/6 calibrate this device"
mkdir -p results/device && cp -n results/calibration.json results/device/calibration_firstdevice.json 2>/dev/null || true
$PY -m experiments.exp00_calibrate && cp results/calibration.json $OUT/
echo "== 4/6 who wires the memory (one model, no ballast; Amendment 14 design)"
$PY experiments/exp12_wired_accounting.py && cp results/exp12_wired_accounting.csv $OUT/
echo "== 5/6 8-bit KV peak memory (one model, no ballast)"
$PY -m experiments.exp06_kv_memory && cp results/exp06_kv_memory.csv $OUT/
echo "== 5b/6 8-bit KV with a smaller prefill chunk (one model, no ballast; the 21-34% saving of Sec. V) -- optional, continues on failure"
$PY -m experiments.exp08_kv8_prefill && cp results/exp08_kv8_prefill.csv $OUT/ || echo "step 5b failed; continuing"
echo "== 5c/6 rotating-window root cause (one model, no ballast; Sec. V-E) -- optional, continues on failure"
$PY -m experiments.exp09b_window_rootcause && cp results/exp09b_window_rootcause.csv $OUT/ || echo "step 5c failed; continuing"
if [ "$SAFE_ONLY" = "1" ]; then
  tar czf results/device_bundle_$H.tar.gz $OUT results/raw/exp12_wired 2>/dev/null
  echo "DONE (--safe-only, no memory stress) -> results/device_bundle_$H.tar.gz"; exit 0
fi
echo "== 6/6 single-target sweep, four models resident, every cell gated on predicted wired memory"
TOTAL=$($PY -c "import psutil; print(psutil.virtual_memory().total / 2**30)")
LEVELS=$($PY -c "t=$TOTAL; print(','.join(f'{round(t*f*4)/4:g}' for f in (0, 0.125, 0.25, 0.3125, 0.375)))")
echo "ballast levels (GiB): $LEVELS  (cells above the wired ceiling are refused and logged)"
$PY -m experiments.exp01_cliff --models router,extractor,summarizer,reasoner --ballast "$LEVELS" --ctx 2048,8192 --gen 64 --reps 3 \
    --cooldown 30 --swap-cap-gib 3 --tag second_device | tee $OUT/sweep.log
tar czf results/device_bundle_$H.tar.gz $OUT results/raw/exp01_second_device_* results/raw/exp12_wired 2>/dev/null
echo "DONE -> results/device_bundle_$H.tar.gz"
