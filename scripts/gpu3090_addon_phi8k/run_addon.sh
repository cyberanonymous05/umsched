#!/usr/bin/env bash
# Addon A for the 3090 kit (Amendment 54, addendum A): rerun Phi-4-mini-instruct with the LongRoPE fix, plus a read-only machine record.
#   bash run_addon.sh             full run (about 15-30 min)
#   ONLY_CHECK=1 bash run_addon.sh   preflight only
# Uses the main kit folder (KIT=/path/to/gpu3090_kit if it is not the parent folder or /root/gpu3090_kit). No sudo, no GPU settings.
set -u
ADDON="$(cd "$(dirname "$0")" && pwd)"
KIT="${KIT:-$(dirname "$ADDON")}"
[ -f "$KIT/run_all.sh" ] || KIT=/root/gpu3090_kit
OUT="$ADDON/out"; mkdir -p "$OUT/logs" "$OUT/t1"
log() { echo "[$(date '+%F %T')] $*" | tee -a "$OUT/progress.log"; }
die() { log "STOP: $*"; exit 1; }
status() { printf '%s\t%s\t%s\n' "$(date '+%F %T')" "$1" "$2" >> "$OUT/status.tsv"; }
M=Phi-4-mini-instruct; REPO=microsoft/Phi-4-mini-instruct; REV=cfbefacb99257ffa30c83adab238a50856ac3083

[ -f "$OUT/GUARD_TRIPPED" ] && { cat "$OUT/GUARD_TRIPPED"; die "the GPU guard tripped earlier. Not running again. Report out/GUARD_TRIPPED."; }

# ---------------------------------------------------------------- preflight (read-only)
log "preflight (addon A)"
[ "$(uname -s)" = Linux ] || die "Linux with an NVIDIA GPU needed"
command -v nvidia-smi >/dev/null || die "nvidia-smi not found"
[ -f "$KIT/run_all.sh" ] && [ -f "$KIT/guard.py" ] && [ -d "$KIT/code/experiments" ] || die "main kit not found (looked in $KIT). Copy gpu3090_kit there or run with KIT=/path/to/gpu3090_kit"
(cd "$ADDON" && sha256sum -c --quiet SHA256SUMS) || die "addon files changed (SHA256SUMS mismatch). Do not edit them; re-copy the addon."
(cd "$KIT" && sha256sum -c --quiet SHA256SUMS) || die "main kit protocol files changed (SHA256SUMS mismatch in $KIT)."
GPU=$(nvidia-smi --query-gpu=index,name --format=csv,noheader | grep -i '3090' | head -1 | cut -d, -f1 | tr -d ' ')
[ -n "$GPU" ] || die "no RTX 3090 / 3090 Ti found"
USED=$(nvidia-smi -i "$GPU" --query-gpu=memory.used --format=csv,noheader,nounits | tr -d ' ')
APPS=$(nvidia-smi -i "$GPU" --query-compute-apps=pid --format=csv,noheader | grep -c . || true)
{ [ "$USED" -gt 1500 ] || [ "$APPS" -gt 0 ]; } && die "GPU $GPU is in use (${USED} MiB, ${APPS} processes). Wait; do not stop other jobs."
[ -f "$KIT/out/.running" ] && kill -0 "$(cat "$KIT/out/.running")" 2>/dev/null && die "the main kit is running; wait for it"
FREE=$(df -Pk "$KIT" | awk 'NR==2{print int($4/1048576)}'); [ "$FREE" -ge 15 ] || die "need 15 GB free disk, have ${FREE} GB"
TEMP=$(nvidia-smi -i "$GPU" --query-gpu=temperature.gpu --format=csv,noheader,nounits | tr -d ' '); [ "$TEMP" -lt 75 ] || die "GPU already at ${TEMP} C"
log "preflight OK: GPU $GPU $(nvidia-smi -i "$GPU" --query-gpu=name,driver_version --format=csv,noheader), ${FREE} GB free, ${TEMP} C, kit $KIT"
[ "${ONLY_CHECK:-0}" = 1 ] && exit 0
echo $$ > "$OUT/.running"; trap 'rm -f "$OUT/.running"' EXIT
export CUDA_VISIBLE_DEVICES="$GPU"
guard() { python3 "$KIT/guard.py" --out "$OUT" --gpu "$GPU" "$@"; }

# ---------------------------------------------------------------- A2: machine record (read-only; answers "same machine as Amendments 20/21/24?")
{ date; uname -a
  nvidia-smi --query-gpu=name,uuid,vbios_version,driver_version,memory.total,power.limit,pci.bus_id --format=csv
  echo "nproc: $(nproc)"; free -g | head -2; lscpu 2>/dev/null | grep -E '^(Model name|CPU\(s\)|Socket)'
  echo "--- earlier second-platform folders (Amendments 20/21/24 used /root/umsched_second_platform):"
  ls -ld /root/umsched_second_platform /root/*umsched* /root/*second_platform* 2>&1 | sort -u
  if [ -d /root/umsched_second_platform ]; then
    echo "--- GPU names recorded inside it:"; grep -rhoIE 'NVIDIA GeForce RTX 3090( Ti)?' /root/umsched_second_platform 2>/dev/null | sort | uniq -c
    echo "--- newest files:"; find /root/umsched_second_platform -maxdepth 3 -type f -printf '%TY-%Tm-%Td %p\n' 2>/dev/null | sort | tail -5
  fi
} > "$OUT/machine_identity.txt" 2>&1
{ date; uname -a; nvidia-smi; python3 --version; } > "$OUT/env_machine.txt" 2>&1

# ---------------------------------------------------------------- environment: reuse the kit's torch venv, else build the same one here
PYT="$KIT/.venv-torch/bin/python"
if [ ! -f "$KIT/.venv-torch/.ok" ]; then
  log "kit torch venv missing; building the same pinned venv in the addon folder (5-10 min)"
  V="$ADDON/.venv-torch"; PYT="$V/bin/python"
  if [ ! -f "$V/.ok" ]; then
    rm -rf "$V"; python3 -m venv "$V" && "$V/bin/pip" -q install --upgrade pip \
      && "$V/bin/pip" -q install "torch~=2.7.0" "transformers~=5.21.0" pandas pyarrow scipy numpy huggingface_hub safetensors > "$OUT/logs/venv.log" 2>&1 \
      && touch "$V/.ok" || die "venv failed (see out/logs/venv.log)"
  fi
fi
"$PYT" -m pip freeze > "$OUT/env_pip_freeze.txt" 2>&1
"$PYT" -c "import transformers,sys; v=transformers.__version__; print(v); sys.exit(0 if v.startswith('5.21') else 3)" > "$OUT/transformers_version.txt" 2>&1 \
  || die "transformers is not 5.21.x ($(cat "$OUT/transformers_version.txt")); the fix was written for 5.21"

# ---------------------------------------------------------------- model: reuse the kit's download, else fetch the same revision
MD="$KIT/code/models/hf-bf16/$M"
if ! ls "$MD"/*.safetensors >/dev/null 2>&1; then
  log "downloading $REPO at $REV (~7.7 GB)"
  "$PYT" -c "import sys; from huggingface_hub import snapshot_download as s; s(sys.argv[1], revision=sys.argv[2], local_dir=sys.argv[3], allow_patterns=['*.json','*.safetensors','*.txt','*.model','*.tiktoken','*.jinja'])" \
    "$REPO" "$REV" "$MD" > "$OUT/logs/download.log" 2>&1 || die "download failed (see out/logs/download.log)"
fi
[ -f "$KIT/out/model_revisions.json" ] && cp "$KIT/out/model_revisions.json" "$OUT/model_revisions_kit.json"

# ---------------------------------------------------------------- A1: Phi-4-mini with the LongRoPE fix
run() {  # name, which
  [ -f "$OUT/done_$1" ] && return 0
  log "A1 $1 (about 5-15 min)"
  (cd "$KIT/code" && export PYTHONPATH="$KIT/code:$ADDON/addon_code" ADDON_RESULTS="$OUT/t1" && \
     guard --name "$1" -- "$PYT" -m phi_longrope_fix "$2" --models "$M" --tasks nll,passkey) > "$OUT/logs/$1.log" 2>&1
  local rc=$?
  [ $rc -eq 99 ] && { status "$1" "GUARD TRIPPED"; die "GPU guard tripped during $1. Stopped. Do not rerun; report out/GUARD_TRIPPED."; }
  [ $rc -eq 0 ] && { touch "$OUT/done_$1"; status "$1" OK; return 0; }
  status "$1" "FAILED rc=$rc (see out/logs/$1.log)"; return 1
}
if [ ! -f "$OUT/done_a1_quality" ]; then rm -f "$OUT"/t1/kvq_*_"$M".csv "$OUT"/t1/kvv_*_"$M".csv "$OUT"/done_a1_variants; fi
run a1_quality quality && { [ -f "$OUT/done_a1_variants" ] || rm -f "$OUT"/t1/kvv_*_"$M".csv; run a1_variants variants; }

# ---------------------------------------------------------------- summary and package
log "summarizing"
"$PYT" "$ADDON/addon_code/summarize_addon.py" --out "$OUT" --ref "$ADDON/ref_first_run" > "$OUT/logs/summary.log" 2>&1 || log "summary FAILED (see out/logs/summary.log)"
cp "$ADDON/PREDICTIONS_PHI8K.md" "$ADDON/SHA256SUMS" "$OUT/"
Z="$ADDON/gpu3090_addonA_results_$(date +%Y%m%d_%H%M).zip"
(cd "$ADDON" && "$PYT" -c "import shutil,sys; shutil.make_archive(sys.argv[1][:-4], 'zip', '.', 'out')" "$Z")
log "DONE. Bring back this file: $Z  sha256 $(sha256sum "$Z" | cut -d' ' -f1)"
cat "$OUT/status.tsv" 2>/dev/null | tee -a "$OUT/progress.log"
