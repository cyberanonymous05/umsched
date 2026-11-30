#!/bin/bash
# Amendment 10 (a),(b): validate the 8-bit KV + prefill-chunk-256 recipe. Quality first (decides whether the recipe may be claimed), then hardware peaks.
cd "$(dirname "$0")/.."
export PYTHONPATH=.
PY=.venv/bin/python
while pgrep -f "[p]ipeline_kv8.sh" >/dev/null || pgrep -f "[e]xperiments.exp0" >/dev/null; do sleep 15; done
echo "recipe start $(date)" >> results/recipe.log
for m in router extractor summarizer reasoner; do
  $PY -m experiments.exp04_quality --model $m --bits 16,8 --ctx 8192 --score 64 --windows 20 --step 256 --tag recipe_$m 2>&1 | grep -E "mean_nll|OUT|Traceback" >> results/recipe.log
done
echo "recipe nll done $(date)" >> results/recipe.log
$PY -m experiments.exp07_mmlu_kv --bits 16,8 --step 256 --tag _step256 2>&1 | grep -E "acc|OUT|Traceback" >> results/recipe.log
echo "recipe mmlu done $(date)" >> results/recipe.log
for cfg in "0 0 fp16" "8 2048 kv8_s2048" "8 256 kv8_s256"; do
  set -- $cfg
  $PY -m experiments.exp01_cliff --models router,extractor,summarizer,reasoner --target reasoner --ballast 5 --ctx 8192,16384 --gen 64 --reps 2 \
     --cooldown 30 --swap-cap-gib 4 --kv-bits $1 --prefill-step $2 --tag recipe_$3 2>&1 | grep -E "^\[b|OUT|Traceback" >> results/recipe.log
done
echo "recipe hw done $(date)" >> results/recipe.log
./scripts/finalize.sh >> results/recipe.log 2>&1
echo "recipe finalized $(date)" >> results/recipe.log
