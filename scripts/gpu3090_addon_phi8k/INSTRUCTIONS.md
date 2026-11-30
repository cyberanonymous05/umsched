# Instructions for the operator on the RTX 3090 Ti machine: addon A (Access-2026-57039, Amendment 54 addendum A)

This addon reruns ONE model (Phi-4-mini-instruct) of the earlier kit's task T1 with a fix for a harness bug, and records which machine
this is. Read `PREDICTIONS_PHI8K.md` first (why, what runs, predictions). It needs the main kit folder `gpu3090_kit` from the first run,
with its venv `.venv-torch` and downloaded models. If the venv or the Phi-4-mini weights are gone, the script rebuilds or re-downloads
only those (same pins, same revision).

## Do, in this order

1. Put this folder inside the main kit folder (e.g. `/root/gpu3090_kit/gpu3090_addon_phi8k`) and `cd` into it.
   If the kit is elsewhere, prefix the commands with `KIT=/path/to/gpu3090_kit`.
2. Preflight only: `mkdir -p out && ONLY_CHECK=1 bash run_addon.sh`. If it prints `STOP:`, note the exact reason and stop.
3. Run in the background: `setsid nohup bash run_addon.sh > out/console.log 2>&1 < /dev/null &` (about 15-30 min).
4. Check every 5-10 minutes: `tail -5 out/progress.log; cat out/status.tsv`.
5. When `out/progress.log` says `DONE`, report: the zip path and sha256 from the DONE line, every line of `out/SUMMARY_ADDON.md`
   under the predictions (P0-P3), any FAILED line in `out/status.tsv` with the last 30 lines of its log, and the content of
   `out/machine_identity.txt`.
6. Bring `gpu3090_addonA_results_*.zip` back to the Mac. Do not interpret further; the authors re-check every number.

## Never

- No sudo, apt or system-wide pip. No change to drivers, power limits, clocks, fans or any GPU setting. Do not touch other users' processes.
- Do not edit any hash-checked file: this addon's `PREDICTIONS_PHI8K.md`, `addon_code/*`, `ref_first_run/*`, `run_addon.sh`, or the main
  kit's protocol files. Do not change the model, contexts, windows, thresholds or the fix.
- Do not run any other GPU job at the same time. Do not rerun the main kit's tasks.
- Do not upload anything anywhere. Results leave only as the zip.
- If `out/GUARD_TRIPPED` exists, stop and report it. Do not rerun, do not raise the limit.

## If something fails

Report it with the exact error. You may fix only an environment problem that does not change what is measured (e.g. a missing pip
package inside the venv); write the exact change into `out/DEVIATIONS.md` and rerun `bash run_addon.sh` (finished steps are skipped).
For anything else, stop and ask the authors.
