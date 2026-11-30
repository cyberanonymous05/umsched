# Runbook

## State of the project (2026-10-05)
- Harness, policies, simulator, analysis scripts: done, 22 unit tests (`.venv/bin/python -m pytest -q tests`).
- Controller frozen (v2): `results/selected_variant.frozen.json` (PREREGISTRATION.md, Amendments 4-6).
- Pipeline: `scripts/pipeline_phase3.sh` -> hardware held-out (A: all policies @ ballast 4 GiB, 0.6/0.9 req/s; B: admission-controlled policies @ ballast 5)
  -> quality suite. Logs: `results/phase3.log`, `results/quality_suite_full.log`.

## If the machine rebooted / the session died
```bash
cd "/Users/USER/Desktop/quantum hypothesis"
nohup scripts/pipeline_phase3.sh > /dev/null 2>&1 < /dev/null &      # resumable: finished cells are skipped
```
Background jobs started from an interactive terminal session die with it; macOS has no `setsid` (use plain `nohup`).

## Safety rules (learned the hard way: ballast 7 GiB + 16K ctx kernel-panicked this Mac)
- Never run ballast >= 6 GiB together with a policy that has no admission control. Ballast 6 only for single-request characterisation.
- Sampler aborts a cell on swap growth > cap, critical pressure > 3 s, or available RAM < 0.25 GiB for 2 s.
- Wired ballast cannot be compressed or swapped; it is harsher than a physically smaller RAM.

## After phase 3 finishes
```bash
R=results/raw/exp03_heldout_hw
.venv/bin/python analysis/policy_summary.py $R          # -> cells.csv
.venv/bin/python analysis/make_tables.py $R             # -> tables/*.tex|csv, Gate 2 verdict
.venv/bin/python analysis/plot_policies.py $R
.venv/bin/python analysis/quality_table.py              # -> results/quality_table.csv
.venv/bin/python analysis/sim_summary.py results/sim_heldout_conv_r0.45.csv
.venv/bin/python analysis/final_report.py               # -> results/SUMMARY.md
```

## Hardware stress runs: STOPPED (2026-10-06)
Three kernel panics occurred during this study, all at 14.88-14.89 GiB wired on a 16 GiB machine (`results/known_failures.json`). Two were caused by experiment design, not by the
system under test. No further stress runs were made and none are needed for the results in the paper.

If you choose to run more:
1. Save your work. These runs can reboot the machine without warning.
2. Gate every cell with `umsched/safety.py::check_cell` (predicted WIRED memory, ceiling 13 GiB). Demand/capacity does NOT predict the failure: the third panic happened at rho 0.84.
3. `tests/test_basics.py::test_safety_gate_refuses_every_configuration_that_panicked_the_machine` must pass; it asserts the gate rejects all three known-bad configurations.
4. The monitoring thread no longer shells out to `sysctl` (it stalled under pressure and disarmed the aborts) and now aborts if its own telemetry stalls.

Scripts marked NOT RUN: `scripts/run_ballast_validity.sh`, `scripts/run_recipe_hw.sh`, `scripts/second_device_kit.sh`, `experiments/exp11_rho_sweep.py`.

## Mechanism experiments (Amendments 14-15) -- safe: one model, no ballast
- `experiments/exp12_wired_accounting.py` -- wired memory before/while/after one model executes (MLX), three wired-limit settings; about 6 min.
- `experiments/exp13_llamacpp_crosscheck.py --models router,extractor` -- llama.cpp buffers, wiring and KV precision; needs `brew install llama.cpp`
  and the GGUF files in `models/gguf/`; a watchdog kills the server above 12.5 GiB wired; about 3 min per model.
- `experiments/exp01_cliff.py` now refuses every wired-ballast cell whose predicted wired memory exceeds 13/16 of RAM (umsched/safety.py).

