#!/bin/bash
# Software-level replication on a SECOND PLATFORM that is NOT an Apple device (PREREGISTRATION Amendment 20):
# MLX 0.32.3 + mlx-lm 0.32.0 on Linux x86_64 with an NVIDIA GPU (CUDA backend). Tested on an RTX 3090 (24 GiB), driver 580.
# It can replicate only claims that need 16-bit KV caches and are properties of the runtime version (the rotating-window masking bug, Sec. V-E).
# It CANNOT test unified memory, wired memory, shielding, the failure level, or quantized KV: the MLX CUDA backend has no quantized_matmul
# for the batched prefill shapes ("No implementation for problem shape ..."), and the CPU backend is far too slow (a 2,048-token prefill of
# Qwen3-0.6B with an 8-bit cache did not finish in 10 minutes).
# usage: scripts/second_platform_linux.sh [workdir]        (about 30-40 min after downloads; needs ~6 GB of disk and network access)
set -e
SRC="$(cd "$(dirname "$0")/.." && pwd)"
RUN="${1:-$SRC/../umsched_second_platform}"          # run in a COPY: the experiments write fixed filenames under results/
VENV="$SRC/.venv-linux"
python3 -m venv "$VENV" && "$VENV/bin/pip" -q install --upgrade pip
"$VENV/bin/pip" -q install "mlx[cuda12]==0.32.3" "mlx-lm==0.32.0" pandas scipy psutil pyarrow nvidia-cuda-runtime-cu12 nvidia-cuda-cccl-cu12
# MLX's CUDA backend JIT-compiles kernels and needs CUDA headers; without a CUDA toolkit, assemble a CUDA_HOME from the pip header packages.
SP=$("$VENV/bin/python" -c "import site;print(site.getsitepackages()[0])")
export CUDA_HOME="$SRC/../cuda_home"; mkdir -p "$CUDA_HOME/include"
for d in "$SP/nvidia/cuda_runtime/include" "$SP/nvidia/cuda_cccl/include"; do for f in "$d"/*; do ln -sfn "$f" "$CUDA_HOME/include/$(basename "$f")"; done; done
mkdir -p "$RUN" && (cd "$SRC" && tar cf - --exclude=./.venv-linux --exclude=./models --exclude=./paper --exclude=./paper_access --exclude=__pycache__ .) | (cd "$RUN" && tar xf -)
mkdir -p "$SRC/models" && ln -sfn "$SRC/models" "$RUN/models"
for m in Qwen3-0.6B-4bit Llama-3.2-1B-Instruct-4bit Qwen3-1.7B-4bit Qwen3-4B-4bit; do
  [ -f "$SRC/models/$m/config.json" ] || bash "$SRC/scripts/fetch_model.sh" "mlx-community/$m" "$SRC/models/$m"
done
cd "$RUN"; export PYTHONPATH="$RUN"
"$VENV/bin/python" - <<'PYEOF'
import os
from huggingface_hub import hf_hub_download
import pandas as pd
os.makedirs("results/data", exist_ok=True)
p = hf_hub_download("Salesforce/wikitext", "wikitext-103-raw-v1/test-00000-of-00001.parquet", repo_type="dataset", local_dir="results/data")
d = pd.read_parquet(p); open("results/data/wikitext103_test.txt", "w").write("\n".join(t for t in d["text"] if t.strip()))
PYEOF
mkdir -p logs
# ONE GPU job at a time: three concurrent jobs ran a 24 GiB card out of memory (exp09 writes its CSV only at the end).
"$VENV/bin/python" -m experiments.exp09_window_anomaly   > logs/exp09.log  2>&1
"$VENV/bin/python" -m experiments.exp09b_window_rootcause > logs/exp09b.log 2>&1
"$VENV/bin/python" -m experiments.exp09c_window_gap       > logs/exp09c.log 2>&1
MLX_CUDA_GRAPH_CACHE_SIZE=20000 "$VENV/bin/python" -m experiments.exp09d_window_onetoken > logs/exp09d.log 2>&1   # one-token prefill needs a large graph cache
mkdir -p "$SRC/results/second_platform"
cp results/exp09_window_anomaly.csv results/exp09b_window_rootcause.csv results/exp09c_window_gap.csv results/exp09d_window_onetoken.csv results/exp09d_summary.json "$SRC/results/second_platform/" 2>/dev/null || true
cd "$SRC" && python3 analysis/second_platform_window.py
