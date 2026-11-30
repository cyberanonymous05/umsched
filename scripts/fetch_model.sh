#!/bin/bash
# usage: fetch_model.sh <hf-repo> <outdir> ; resumable curl download of every file in a model repo
set -e
REPO="$1"; OUT="$2"; mkdir -p "$OUT"
FILES=$(curl -sS "https://huggingface.co/api/models/$REPO" | python3 -c "import sys,json; print('\n'.join(s['rfilename'] for s in json.load(sys.stdin)['siblings']))")
for f in $FILES; do
  mkdir -p "$OUT/$(dirname "$f")"
  curl -sS -L -C - --retry 5 --retry-delay 2 -o "$OUT/$f" "https://huggingface.co/$REPO/resolve/main/$f"
  echo "got $f"
done
