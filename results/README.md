# results/ guide

| File | What it is |
|---|---|
| `SUMMARY.md` | generated digest of every verdict, table and figure list (run `scripts/finalize.sh`) |
| `findings_log.md` | every measured fact with its limits (F1...), the authoritative narrative of what was found |
| `known_failures.json` | failures that left no cell (the kernel panic) |
| `calibration.json` (+ `_v1`) | isolated prefill speed / decode ms / weights / workspace per model |
| `overcommit_fit.json` | fit of latency vs demand/capacity from Gate 1 (no slowdown regime; failure at rho 1.28) |
| `gate1_aggregate.csv`, `fig_gate1.png` | single-target latency vs context per ballast level |
| `quality_table.csv` | KV precision / window dNLL with bootstrap CIs (20-40 windows) |
| `exp06_kv_memory.csv` | isolated memory behaviour of 8-bit KV |
| `exp07_mmlu_summary.csv` | MMLU accuracy under KV precision, paired McNemar |
| `sim_*_pooled.csv`, `sim_*_fig.png` | simulation studies (crash regime; labelled SIMULATION) |
| `selected_variant.frozen.json` | frozen controller v2 (sha256 prefix in PREREGISTRATION.md) |
| `raw/exp03_heldout_hw/` | OFFICIAL held-out hardware run (80 cells) -> `cells.csv`, `tables/`, figures |
| `raw/exp03_heldout_hw_fixwin/`, `_merged/` | rerun of window baselines after the max_kv_size fix, and the corrected merged table |
| `raw/exp03_heldout_hw_b5/` | ballast-5 safety demonstration (admission-controlled policies only) |
| `raw/exp03_explore_b4/`, `_b5/` | EXPLORATORY post-hoc runs (wired-aware controller, residency sweep), seeds 21-25 |
| `raw/exp01_*` | single-target Gate 1 cells; `raw/exp03_gate1b` concurrent Gate 1b + victim probe |
