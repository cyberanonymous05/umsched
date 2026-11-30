#!/usr/bin/env bash
# One command for the RTX 3090 tasks in PREDICTIONS_3090.md:   bash run_all.sh
# Safe to rerun: finished steps are skipped (markers in out/). Works only inside this folder. Never uses sudo, apt or any GPU setting.
# Optional: SKIP="t3 t4" bash run_all.sh   skips tasks;   ONLY_CHECK=1 bash run_all.sh   runs the preflight only.
set -u
KIT="$(cd "$(dirname "$0")" && pwd)"
CODE="$KIT/code"; OUT="$KIT/out"; mkdir -p "$OUT/logs" "$OUT/t1"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$OUT/progress.log"; }
die() { log "STOP: $*"; exit 1; }
status() { printf '%s\t%s\t%s\n' "$(date '+%F %T')" "$1" "$2" >> "$OUT/status.tsv"; }
skip() { case " ${SKIP:-} " in *" $1 "*) return 0;; esac; return 1; }

[ -f "$OUT/GUARD_TRIPPED" ] && { cat "$OUT/GUARD_TRIPPED"; die "the GPU guard tripped earlier. Not running again. Report out/GUARD_TRIPPED to the authors."; }

# ---------------------------------------------------------------- preflight (read-only)
log "preflight"
[ "$(uname -s)" = Linux ] || die "this kit is for Linux with an NVIDIA GPU"
command -v nvidia-smi >/dev/null || die "nvidia-smi not found"
GPU=$(nvidia-smi --query-gpu=index,name --format=csv,noheader | grep -i '3090' | head -1 | cut -d, -f1 | tr -d ' ')
[ -n "$GPU" ] || die "no RTX 3090 found: $(nvidia-smi --query-gpu=name --format=csv,noheader | tr '\n' ';')"
USED=$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
APPS=$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader | grep -c . || true)
if [ "$USED" -gt 1500 ] || [ "$APPS" -gt 0 ]; then
  [ -f "$OUT/.running" ] && kill -0 "$(cat "$OUT/.running")" 2>/dev/null && die "another run_all.sh is already running (pid $(cat "$OUT/.running"))"
  die "GPU $GPU is in use by someone else (${USED} MiB, ${APPS} compute processes). Wait until it is free; do not stop their jobs."
fi
FREE=$(df -Pk "$KIT" | awk 'NR==2{print int($4/1048576)}')
[ "$FREE" -ge 75 ] || die "need 75 GB free disk in $KIT, have ${FREE} GB"
python3 -c 'import sys,venv,ensurepip; assert sys.version_info>=(3,10)' 2>/dev/null || die "need python3 >= 3.10 with the venv module (ask the machine's admin; do not install system packages yourself)"
curl -sfI https://huggingface.co >/dev/null || die "no network access to huggingface.co"
(cd "$KIT" && sha256sum -c --quiet SHA256SUMS) || die "protocol files changed since packaging (SHA256SUMS mismatch: predictions, data or experiment code). Do not edit them; re-copy the kit."
TEMP=$(nvidia-smi -i "$GPU" --query-gpu=temperature.gpu --format=csv,noheader,nounits | tr -d ' ')
[ "$TEMP" -lt 80 ] || die "GPU already at ${TEMP} C before starting"
log "preflight OK: GPU $GPU $(nvidia-smi -i "$GPU" --query-gpu=name,driver_version,memory.total --format=csv,noheader), ${FREE} GB free, ${TEMP} C"
[ "${ONLY_CHECK:-0}" = 1 ] && exit 0
echo $$ > "$OUT/.running"; trap 'rm -f "$OUT/.running"' EXIT
export CUDA_VISIBLE_DEVICES="$GPU"
guard() { python3 "$KIT/guard.py" --out "$OUT" --gpu "$GPU" "$@"; }

# ---------------------------------------------------------------- environment record
{ date; uname -a; nvidia-smi; python3 --version; } > "$OUT/env_machine.txt" 2>&1

# ---------------------------------------------------------------- virtual environments (inside this folder only)
mkvenv() {  # name, pip args...
  local V="$KIT/.venv-$1"; shift
  [ -f "$V/.ok" ] && return 0
  rm -rf "$V"; python3 -m venv "$V" && "$V/bin/pip" -q install --upgrade pip && "$V/bin/pip" -q install "$@" && touch "$V/.ok"
}
cudahome() {  # venv name -> CUDA_HOME assembled from pip header packages (as in scripts/second_platform_linux.sh)
  local V="$KIT/.venv-$1" H="$KIT/.cuda_home-$1"
  local SP; SP=$("$V/bin/python" -c "import site;print(site.getsitepackages()[0])")
  mkdir -p "$H/include"
  for d in "$SP/nvidia/cuda_runtime/include" "$SP/nvidia/cuda_cccl/include"; do [ -d "$d" ] && for f in "$d"/*; do ln -sfn "$f" "$H/include/$(basename "$f")"; done; done
  echo "$H"
}
log "setting up venvs (first time: 10-20 min)"
mkvenv torch "torch~=2.7.0" "transformers~=5.21.0" pandas pyarrow scipy numpy huggingface_hub safetensors > "$OUT/logs/venv_torch.log" 2>&1 \
  || { log "pinned torch/transformers install failed; trying latest transformers (recorded as a deviation)"; echo "transformers~=5.21.0 unavailable; used latest" >> "$OUT/DEVIATIONS.md"
       mkvenv torch "torch~=2.7.0" transformers pandas pyarrow scipy numpy huggingface_hub safetensors >> "$OUT/logs/venv_torch.log" 2>&1 || die "torch venv failed (see out/logs/venv_torch.log)"; }
MLXDEPS="pandas psutil pyarrow huggingface_hub nvidia-cuda-runtime-cu12 nvidia-cuda-cccl-cu12"
skip t2 || mkvenv mlx-pinned "mlx[cuda12]==0.32.3" "mlx-lm==0.32.0" $MLXDEPS > "$OUT/logs/venv_mlx_pinned.log" 2>&1 || log "mlx-pinned venv failed (T2 will be skipped)"
if ! skip t3 || ! skip t4; then
  mkvenv mlx-latest "mlx[cuda12]" mlx-lm $MLXDEPS > "$OUT/logs/venv_mlx_latest.log" 2>&1 || log "mlx-latest venv failed (T3/T4 will be skipped)"
fi
for V in "$KIT"/.venv-*; do [ -x "$V/bin/pip" ] && { echo "== $V"; "$V/bin/pip" freeze; }; done > "$OUT/env_pip_freeze.txt" 2>&1
PYT="$KIT/.venv-torch/bin/python"

# ---------------------------------------------------------------- downloads
if [ ! -f "$OUT/done_download" ]; then
  log "downloading models (~45 GB; time depends on the network)"
  (cd "$CODE" && "$PYT" -m kit_tasks.download --out "$OUT") > "$OUT/logs/download.log" 2>&1 && touch "$OUT/done_download" || die "download failed (see out/logs/download.log)"
fi

runmlx() {  # task name, venv name, python module args...
  local T="$1" VN="$2"; shift 2
  [ -f "$KIT/.venv-$VN/.ok" ] || { log "$T skipped: venv $VN missing"; status "$T" "SKIPPED (no venv)"; return 0; }
  local H; H=$(cudahome "$VN")
  (cd "$CODE" && export CUDA_HOME="$H" PYTHONPATH="$CODE" && guard --name "$T" -- "$KIT/.venv-$VN/bin/python" "$@") > "$OUT/logs/$T.log" 2>&1
  local rc=$?
  [ $rc -eq 99 ] && { status "$T" "GUARD TRIPPED"; die "GPU guard tripped during $T. Stopped. Do not rerun; report out/GUARD_TRIPPED."; }
  [ $rc -eq 0 ] && { status "$T" OK; touch "$OUT/done_$T"; } || { status "$T" "FAILED rc=$rc (see out/logs/$T.log)"; log "$T FAILED rc=$rc; continuing with the next task"; }
}

# ---------------------------------------------------------------- T2: pinned MLX 0.32.3 CUDA, 16-bit peaks
if ! skip t2 && [ ! -f "$OUT/done_t2" ]; then
  log "T2 peaks, pinned MLX (about 15-30 min)"; rm -f "$OUT/t2_peaks_pinned.csv"
  runmlx t2 mlx-pinned -m kit_tasks.peaks_mlx --out "$OUT/t2_peaks_pinned.csv" --bits 16
fi
# ---------------------------------------------------------------- T3: newest MLX CUDA, 16- and 8-bit peaks (exploratory)
if ! skip t3 && [ ! -f "$OUT/done_t3" ]; then
  log "T3 peaks, newest MLX, 16 and 8 bit (about 10-20 min)"; rm -f "$OUT/t3_peaks_latest.csv"
  runmlx t3 mlx-latest -m kit_tasks.peaks_mlx --out "$OUT/t3_peaks_latest.csv" --bits 16,8 --ctxs 4096,8192
fi
# ---------------------------------------------------------------- T4: sink-mask bug in newest mlx-lm (exploratory)
if ! skip t4 && [ ! -f "$OUT/done_t4" ]; then
  log "T4 rotating-window check, newest mlx-lm (about 15-30 min)"; rm -f "$CODE/results/exp09_window_anomaly.csv"
  runmlx t4 mlx-latest -m experiments.exp09_window_anomaly
  [ -f "$CODE/results/exp09_window_anomaly.csv" ] && cp "$CODE/results/exp09_window_anomaly.csv" "$OUT/t4_window_latest.csv"
fi
# ---------------------------------------------------------------- T1: KV precision on five new model families (PyTorch)
if ! skip t1; then
  SP="$CODE/results/second_platform"; mkdir -p "$SP"
  for M in Qwen2.5-1.5B-Instruct granite-3.3-2b-instruct SmolLM3-3B Phi-4-mini-instruct Qwen3-8B; do
    [ -f "$OUT/done_t1_$M" ] && continue
    mkdir -p "$SP/stale"; for f in "$SP"/kv?_*_"$M".csv; do [ -e "$f" ] && mv "$f" "$SP/stale/$(date +%s)_$(basename "$f")"; done
    log "T1 $M (10-40 min per model)"
    (cd "$CODE" && export PYTHONPATH="$CODE" && guard --name "t1_$M" -- "$PYT" -m experiments.second_impl_kv_quality --models "$M" --tasks nll,mmlu,passkey) > "$OUT/logs/t1_quality_$M.log" 2>&1
    rc=$?; [ $rc -eq 99 ] && { status "t1_$M" "GUARD TRIPPED"; die "GPU guard tripped during T1 $M. Stopped. Do not rerun; report out/GUARD_TRIPPED."; }
    if [ $rc -ne 0 ]; then status "t1_$M" "FAILED quality rc=$rc"; log "T1 $M quality FAILED; next model"; continue; fi
    (cd "$CODE" && export PYTHONPATH="$CODE" && guard --name "t1v_$M" -- "$PYT" -m experiments.second_impl_kv_variants --models "$M" --tasks diag,nll,passkey) > "$OUT/logs/t1_variants_$M.log" 2>&1
    rc=$?; [ $rc -eq 99 ] && { status "t1v_$M" "GUARD TRIPPED"; die "GPU guard tripped during T1 variants $M. Stopped. Do not rerun; report out/GUARD_TRIPPED."; }
    if [ $rc -ne 0 ]; then status "t1v_$M" "FAILED variants rc=$rc"; log "T1 $M variants FAILED; next model"; continue; fi
    cp "$SP"/kv?_*_"$M".csv "$OUT/t1/"; touch "$OUT/done_t1_$M"; status "t1_$M" OK
  done
fi

# ---------------------------------------------------------------- summary and package
log "summarizing"
(cd "$CODE" && PYTHONPATH="$CODE" "$PYT" -m kit_tasks.summarize_3090 --out "$OUT") > "$OUT/logs/summary.log" 2>&1 || log "summary FAILED (see out/logs/summary.log); data are still packaged"
cp "$KIT/PREDICTIONS_3090.md" "$KIT/SHA256SUMS" "$OUT/"
Z="$KIT/gpu3090_results_$(date +%Y%m%d_%H%M).zip"
(cd "$KIT" && "$PYT" -c "import shutil,sys; shutil.make_archive(sys.argv[1][:-4], 'zip', '.', 'out')" "$Z")
log "DONE. Bring back this file: $Z  sha256 $(sha256sum "$Z" | cut -d' ' -f1)"
cat "$OUT/status.tsv" 2>/dev/null | tee -a "$OUT/progress.log"
