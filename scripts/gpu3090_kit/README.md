# RTX 3090 kit (Access-2026-57039 resubmission)

## What you do

1. Copy this whole folder (or `gpu3090_kit.zip`, then unzip) to the Linux machine with the RTX 3090 or 3090 Ti.
2. Follow `INSTRUCTIONS.md`. In short, run:
   ```
   cd gpu3090_kit
   mkdir -p out && ONLY_CHECK=1 bash run_all.sh          # preflight only, changes nothing
   nohup bash run_all.sh > out/console.log 2>&1 &         # full run, 3-5 h
   tail -f out/progress.log                               # watch; Ctrl-C stops watching, not the run
   ```
3. When `out/progress.log` says `DONE`, bring back the file `gpu3090_results_<date>.zip` it names. Put it in Downloads on the Mac.

Needs: Linux x86_64, an idle RTX 3090 or 3090 Ti (the preflight accepts either and records the exact name), NVIDIA driver installed, python3 >= 3.10 with venv, 75 GB free disk, internet to huggingface.co.
No sudo, no system changes. Everything (venvs, model weights, results) stays inside this folder; delete the folder afterwards to clean up.
A temperature guard stops a task if the GPU reaches 88 C three times in a row (a 3090 normally runs at 60-80 C).

## What it runs and which reviewer comment it answers

| Task | What | Reviewer comments | Time |
|---|---|---|---|
| T1 | 8-bit / 4-bit KV quality and the four 4-bit variants on five NEW model families (Qwen3-8B, Qwen2.5-1.5B, Phi-4-mini, Granite-3.3-2B, SmolLM3-3B), same protocol as Amendments 21/24 | R1 #3, R1 #7, R7, R4 and R5 (novelty, generality) | 1.5-2.5 h |
| T2 | 16-bit peak memory vs prefill chunk and context on MLX 0.32.3 CUDA; tests the Sec. V-C transient model and whether the predictor needs recalibration on another backend | R1 #7, R4 #4, R7, R5, R1 #1 | 15-30 min |
| T3 | Same with the newest MLX, 16- and 8-bit (does quantized KV now run on CUDA?) - exploratory | R5, R1 #1 | 10-20 min |
| T4 | Is the sink-mask bug still in the newest mlx-lm? - exploratory | R5 ("beyond the specific runtime version") | 15-30 min |

Predictions are fixed in `PREDICTIONS_3090.md` (planned Amendment 54) before any run.

## What a 3090 cannot answer

It is a discrete GPU, not unified memory. Nothing here tests shielding, wired memory, the 14.88 GiB failure level, memory pressure or the
scheduling policies (R1 #2, #4; R3; R4 #2, #3, #5; R8 #2). Those stay answered by narrowed claims, the M2 run (Amendment 53) and the text.
