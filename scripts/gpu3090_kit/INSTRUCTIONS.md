# Instructions for the operator on the RTX 3090 machine

This folder is a self-contained experiment kit for the IEEE Access resubmission Access-2026-57039. It runs four GPU tasks whose
predictions are fixed in `PREDICTIONS_3090.md` before any run, then packages the results as one zip for the authors.
Read `PREDICTIONS_3090.md` and `README.md` first. Everything happens inside this folder.

## Do, in this order

1. `cd` into this folder.
2. Preflight only: `mkdir -p out && ONLY_CHECK=1 bash run_all.sh`. It checks Linux, an idle RTX 3090, 75 GB free disk, python3 >= 3.10
   with venv, network access to huggingface.co, and that the protocol files are unchanged (SHA256SUMS).
   If it prints `STOP:`, note the exact reason and stop. If it says the GPU is in use, wait; never stop other people's jobs.
3. Start the full run in the background: `nohup bash run_all.sh > out/console.log 2>&1 &`
   It takes about 3-5 hours including ~45 GB of downloads. Rerunning `bash run_all.sh` later skips the steps already finished.
4. Check progress every 15-30 minutes, not more often: `tail -5 out/progress.log; cat out/status.tsv`.
5. When `out/progress.log` says `DONE`, read `out/SUMMARY.md` and report:
   the zip path and its sha256 (printed on the DONE line), every prediction line (PASS / FAIL / no data), and every task marked FAILED in
   `out/status.tsv` with the last 30 lines of its log in `out/logs/`.
6. Bring `gpu3090_results_*.zip` back to the Mac. Do not interpret the results further; the authors re-check every number.

## Never

- Never use sudo, apt, or system-wide pip. Never change drivers, power limits, clocks, fans, persistence mode or any GPU setting.
  Never touch other users' processes or files outside this folder.
- Never edit `PREDICTIONS_3090.md`, the data files, `code/experiments/*.py` or `code/umsched/fakequant.py`. They are hash-checked.
- Never change models, contexts, chunk sizes, windows, repetitions or thresholds to make a task pass or run faster.
- Never run a second GPU job while this kit is running.
- Never upload anything: no git push, no Hugging Face upload, no paste sites, no cloud storage. Results leave only as the zip.
- If `out/GUARD_TRIPPED` exists (the GPU reached 88 C three polls in a row), stop. Report it. Do not rerun, do not raise the limit.

## If a task fails

`run_all.sh` records the failure and continues with the next task. Report every failure honestly.
You may fix a crash only when it comes from the environment and the fix does not change what is measured, for example a missing pip package
inside a kit venv, or an API rename in the newest mlx-lm for the exploratory tasks T3/T4. Write every such fix into `out/DEVIATIONS.md`
(what failed, why, which file, the exact change), then rerun only that task, e.g. `SKIP="t1 t2 t4" bash run_all.sh` to rerun T3.
For T1 and T2 (confirmatory) prefer reporting the failure over fixing it. If unsure, stop and ask the authors.
