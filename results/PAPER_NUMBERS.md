# Paper numbers, regenerated from results/

Each line: claim -> value -> source file. Regenerate with `python analysis/paper_numbers.py`.


## Device and runtime (Sec. III)

- **device**: Apple M5, 16 GiB, macOS 27.0.1 build 26A434; MLX 0.32.3, mlx-lm 0.32.0; max recommended working set 11.84 GiB; version: 0.6.0 (build 11429, commit d81235049)  
  _source_: `results/device_info.json (scripts/record_device_info.py)`

## Calibration (Table I)

- **router**: weights 0.31 GiB, prefill 8525 tok/s, decode@2K 5.4 ms, workspace 0.55 GiB  
  _source_: `results/calibration.json`
- **extractor**: weights 0.65 GiB, prefill 5641 tok/s, decode@2K 8.0 ms, workspace 0.59 GiB  
  _source_: `results/calibration.json`
- **summarizer**: weights 0.90 GiB, prefill 3731 tok/s, decode@2K 10.7 ms, workspace 0.53 GiB  
  _source_: `results/calibration.json`
- **reasoner**: weights 2.11 GiB, prefill 1479 tok/s, decode@2K 22.8 ms, workspace 0.49 GiB  
  _source_: `results/calibration.json`

## Gate 1: shielding and abrupt failure (Sec. IV)

- **ballast 0-5 GiB, ctx 2048**: TTFT 1.25-1.27 s, decode 22.3-23.6 ms/token, swap peak <= 1.85 GiB  
  _source_: `results/gate1_aggregate.csv`
- **ballast 0-5 GiB, ctx 8192**: TTFT 5.97-6.22 s, decode 29.2-30.0 ms/token, swap peak <= 2.56 GiB  
  _source_: `results/gate1_aggregate.csv`
- **ballast 0-5 GiB, ctx 16384**: TTFT 14.87-15.29 s, decode 38.9-39.6 ms/token, swap peak <= 4.35 GiB  
  _source_: `results/gate1_aggregate.csv`
- **ballast 6 GiB, ctx 16K**: TTFT 16.8 s (+13% vs ballast 0), decode mean 41.1 ms, max 124 ms  
  _source_: `results/gate1_aggregate.csv`
- **single-target sweep, ballast 0-5 GiB: minimum available RAM**: 0.54 GiB  
  _source_: `results/pooled_shielding.csv (runs exp01_gate1_degraded, exp01_esc_b*, exp01_cliff_uncensored)`
- **rho of failed four-model cells (analytic, 16-bit KV assumed)**: b7_c16384 1.28; b5_c16384 0.93  
  _source_: `results/overcommit_fit.json`
  _note_: b5_c16384 is the 8-bit-KV recipe panic; its rho assumes 16-bit KV and omits the 8-bit prefill transient, so the paper reports no rho for it (Table II).
- **kernel panics**: 3: exp01_cliff_uncensored ballast 7 ctx 16384 wired 14.89 GiB; exp01_recipe_kv8_s2048 ballast 5 ctx 16384 wired 14.89 GiB; exp11_rho_sweep ballast 6.3 ctx 32768 wired 14.88 GiB rho 0.84  
  _source_: `results/known_failures.json`

## Pooled shielding over all hardware requests (Sec. IV, Fig. 2; observational, Amendment 13)

- **coverage**: 11,953 requests, 247 cells, 16 runs; warning-level pressure in 19.8% of requests, critical in 0.7%; swap-out up to 113,591 pages/s; available RAM down to 0.44 GiB; wired up to 14.81 GiB  
  _source_: `results/pooled_shielding_summary.json (analysis/pooled_shielding.py)`
- **one concurrent request multiplies decode time by**: 2.27 (95% CI 2.24-2.31)  
  _source_: `results/pooled_shielding_summary.json (analysis/pooled_shielding.py)`
- **solo decodes**: n=3,599 in 247 cells; median ratio 0.973 with no swap-out (n=3,382), 0.999 above 5,000 pages/s (n=144)  
  _source_: `results/pooled_shielding_summary.json (analysis/pooled_shielding.py)`
- **solo, within-family fixed effects**: 13 families, 3,498 requests: warning +2.0% (+1.4 to +2.9%), critical -0.1% (-2.4 to +2.4%), swap-out +0.06% per 1,000 pages/s; per family (7 with >= 20 decodes per condition) +0.6% to +4.6%  
  _source_: `results/pooled_shielding_summary.json (analysis/pooled_shielding.py)`
- **all requests, within-family, concurrency modelled**: warning -3.0%, critical -9.0%, swap-out +0.25% per 1,000 pages/s  
  _source_: `results/pooled_shielding_summary.json (analysis/pooled_shielding.py)`
- **robustness of the solo warning effect**: by solo threshold <0.05: +2.09%, <0.1: +2.03%, <0.25: +2.20%, <0.5: +3.35%; leave one family out +1.51% to +2.48%  
  _source_: `results/pooled_shielding_summary.json (analysis/pooled_shielding.py)`
- **prefill**: warning +5.0% (+1.4 to +8.9%); +0.97% per 1,000 pages/s swap-out, i.e. +10% at 10,000 pages/s  
  _source_: `results/pooled_shielding_summary.json (analysis/pooled_shielding.py)`
- **highest wired without a panic**: 14.85 GiB (exp01_esc_b7_1791140530/b7_c16384, completed=False); highest in a completed cell 14.81 GiB  
  _source_: `results/gate_validation.csv (analysis/gate_validation.py)`
- **safety gate, retrospective**: 32 single-target cells; prediction error median +0.20 GiB, min -0.44, max +1.73; refuses 20 cells that ran without a panic (observed 11.54-14.85 GiB); admits all cells below 11.54 GiB  
  _source_: `results/gate_validation.csv (analysis/gate_validation.py)`
- **safety gate on the panic configurations**: exp01_cliff_uncensored: predicted 16.03 GiB vs observed 14.89 (under-prediction -1.14), refused=True; exp01_recipe_kv8_s2048: predicted 17.02 GiB vs observed 14.89 (under-prediction -2.13), refused=True; exp11_rho_sweep: predicted 9.02 GiB vs observed 14.88 (under-prediction 5.86), refused=True  
  _source_: `results/gate_validation.csv (analysis/gate_validation.py)`

## Who wires the memory (Sec. IV-C, Table II; exp12, Amendment 14)

- **idle and after-request wired increase, all runs**: max |delta| after load 0.009 GiB, 5 s after request 0.008 GiB, after exit 0.010 GiB  
  _source_: `results/exp12_wired_accounting.csv (experiments/exp12_wired_accounting.py)`
- **reasoner / cap1g**: during request +4.01 to +4.43 GiB; MLX peak 3.73 GiB; TTFT 5.996 s; decode 30.22 ms  
  _source_: `results/exp12_wired_accounting.csv (experiments/exp12_wired_accounting.py)`
- **reasoner / default**: during request +4.61 to +4.68 GiB; MLX peak 3.73 GiB; TTFT 6.042 s; decode 30.40 ms  
  _source_: `results/exp12_wired_accounting.csv (experiments/exp12_wired_accounting.py)`
- **reasoner / nolimit**: during request +3.74 to +3.96 GiB; MLX peak 3.73 GiB; TTFT 6.002 s; decode 29.92 ms  
  _source_: `results/exp12_wired_accounting.csv (experiments/exp12_wired_accounting.py)`
- **router / cap1g**: during request +2.35 to +2.36 GiB; MLX peak 1.78 GiB; TTFT 1.262 s; decode 11.82 ms  
  _source_: `results/exp12_wired_accounting.csv (experiments/exp12_wired_accounting.py)`
- **router / default**: during request +2.36 to +2.36 GiB; MLX peak 1.78 GiB; TTFT 1.267 s; decode 11.88 ms  
  _source_: `results/exp12_wired_accounting.csv (experiments/exp12_wired_accounting.py)`
- **router / nolimit**: during request +2.35 to +2.35 GiB; MLX peak 1.78 GiB; TTFT 1.253 s; decode 11.69 ms  
  _source_: `results/exp12_wired_accounting.csv (experiments/exp12_wired_accounting.py)`
- **router: default vs limit disabled**: TTFT x1.012, decode x1.017  
  _source_: `results/exp12_wired_accounting.csv (experiments/exp12_wired_accounting.py)`
- **reasoner: default vs limit disabled**: TTFT x1.007, decode x1.016  
  _source_: `results/exp12_wired_accounting.csv (experiments/exp12_wired_accounting.py)`
- **idle system wired memory before each exp12 run**: median 2.27 GiB (range 2.26-2.27, n=18)  
  _source_: `results/raw/exp12_wired/*.json`
- **wired excess over MLX peak**: +0.02 to +0.95 GiB  
  _source_: `results/exp12_wired_accounting.csv (experiments/exp12_wired_accounting.py)`

## Second runtime: llama.cpp (Sec. V-D, Table V; exp13, Amendment 15)

- **version**: version: 0.6.0 (build 11429, commit d81235049)  
  _source_: `results/exp13_summary.json (analysis/llamacpp_summary.py; raw logs in results/raw/exp13_llamacpp/)`
- **Qwen3-0.6B: KV buffer f16 -> q8_0**: 924 -> 491 MiB (-46.9%)  
  _source_: `results/exp13_summary.json (analysis/llamacpp_summary.py; raw logs in results/raw/exp13_llamacpp/)`
- **Qwen3-0.6B: GPU memory above weights, q8_0 vs f16 (fused attention)**: -44.2% (chunk 512), -42.2% (chunk 2048); TTFT x1.10 / x1.05; decode x0.77 / x0.77  
  _source_: `results/exp13_summary.json (analysis/llamacpp_summary.py; raw logs in results/raw/exp13_llamacpp/)`
- **Qwen3-0.6B: non-fused compute buffer**: 303 MiB (512) -> 1210 MiB (2048); 4.58 bytes per added score element; q8_0 V without fused attention refused: True  
  _source_: `results/exp13_summary.json (analysis/llamacpp_summary.py; raw logs in results/raw/exp13_llamacpp/)`
- **Qwen3-0.6B: idle wired / GPU buffers**: 0.92 to 1.01  
  _source_: `results/exp13_summary.json (analysis/llamacpp_summary.py; raw logs in results/raw/exp13_llamacpp/)`
- **Llama-3.2-1B: KV buffer f16 -> q8_0**: 264 -> 140 MiB (-46.9%)  
  _source_: `results/exp13_summary.json (analysis/llamacpp_summary.py; raw logs in results/raw/exp13_llamacpp/)`
- **Llama-3.2-1B: GPU memory above weights, q8_0 vs f16 (fused attention)**: -36.8% (chunk 512), -22.4% (chunk 2048); TTFT x1.03 / x1.01; decode x1.07 / x0.95  
  _source_: `results/exp13_summary.json (analysis/llamacpp_summary.py; raw logs in results/raw/exp13_llamacpp/)`
- **Llama-3.2-1B: non-fused compute buffer**: 563 MiB (512) -> 2250 MiB (2048); 4.26 bytes per added score element; q8_0 V without fused attention refused: True  
  _source_: `results/exp13_summary.json (analysis/llamacpp_summary.py; raw logs in results/raw/exp13_llamacpp/)`
- **Llama-3.2-1B: idle wired / GPU buffers**: 0.96 to 1.00  
  _source_: `results/exp13_summary.json (analysis/llamacpp_summary.py; raw logs in results/raw/exp13_llamacpp/)`

## KV precision (Sec. V)

- **kv8bit dNLL range**: -0.007 to +0.014, max upper bound 0.021, passes 0.05 bound: 8/8  
  _source_: `results/quality_table.csv`
- **kv4bit dNLL range**: +0.146 to +4.255, max upper bound 4.449, passes 0.05 bound: 0/8  
  _source_: `results/quality_table.csv`
- **MMLU 4-bit KV**: router 0.410->0.323 (p=0.010); extractor 0.427->0.403 (p=0.401); summarizer 0.530->0.473 (p=0.053); reasoner 0.633->0.627 (p=0.824)  
  _source_: `results/exp07_mmlu_summary.csv`
- **MMLU 8-bit KV**: router 0.410->0.423 (p=0.424); extractor 0.427->0.423 (p=1.000); summarizer 0.530->0.543 (p=0.219); reasoner 0.633->0.630 (p=1.000)  
  _source_: `results/exp07_mmlu_summary.csv`
- **peak above weights @8K, 16->8 bit (default chunk)**: extractor 0.80->2.66; reasoner 1.62->2.97; router 1.47->2.27; summarizer 1.43->1.79  
  _source_: `results/exp06_kv_memory.csv`
- **ratio of 8-bit to 16-bit peak above weights @8K (default chunk)**: extractor x3.33; reasoner x1.84; router x1.55; summarizer x1.25  
  _source_: `results/exp06_kv_memory.csv`
- **MMLU non-inferiority, 8-bit, chunk 256 (margin -0.02, post hoc)**: 4/4 models; lowest one-sided 95% bound -0.018; extractor +0.000 [-0.006, +0.006]; reasoner -0.003 [-0.014, +0.010]; router +0.020 [-0.015, +0.052]; summarizer +0.010 [-0.018, +0.036]  
  _source_: `results/kv_noninferiority.csv (analysis/kv_noninferiority.py)`
- **MMLU non-inferiority, 4-bit, default chunk 2048 (margin -0.02, post hoc)**: 0/4 models; lowest one-sided 95% bound -0.138; extractor -0.023 [-0.064, +0.019]; reasoner -0.007 [-0.032, +0.020]; router -0.087 [-0.138, -0.031]; summarizer -0.057 [-0.102, -0.008]  
  _source_: `results/kv_noninferiority.csv (analysis/kv_noninferiority.py)`
- **MMLU non-inferiority, 8-bit, default chunk 2048 (margin -0.02, post hoc)**: 4/4 models; lowest one-sided 95% bound -0.017; extractor -0.003 [-0.003, +0.003]; reasoner -0.003 [-0.017, +0.013]; router +0.013 [-0.010, +0.032]; summarizer +0.013 [-0.003, +0.020]  
  _source_: `results/kv_noninferiority.csv (analysis/kv_noninferiority.py)`
- **rotating window root cause, Llama-3.2-1B**: excess over sink control: as shipped +1.775 [+1.547, +2.011], sink mask fixed +0.320 [+0.206, +0.440]; fixed vs full cache +0.322; share removed 82%  
  _source_: `results/exp09b_summary.csv (analysis/window_rootcause.py; Amendment 16)`
- **gap control (original positions), Llama-3.2-1B**: excess over sink +0.018 [+0.011, +0.025]; fixed window minus gap +0.302 [+0.189, +0.420]  
  _source_: `results/exp09b_summary.csv (Amendment 17)`
- **rotating window root cause, Qwen3-4B**: excess over sink control: as shipped -0.002, fixed -0.020; fixed vs full +0.006  
  _source_: `results/exp09b_summary.csv (analysis/window_rootcause.py; Amendment 16)`
- **gap control (original positions), Qwen3-4B**: excess over sink +0.003 [-0.008, +0.017]; fixed window minus gap -0.024 [-0.049, -0.003]  
  _source_: `results/exp09b_summary.csv (Amendment 17)`
- **rotating window root cause, Qwen3-0.6B**: excess over sink control: as shipped +0.512 [+0.376, +0.652], sink mask fixed +0.011 [-0.005, +0.030]; fixed vs full cache +0.042; share removed 98%  
  _source_: `results/exp09b_summary.csv (analysis/window_rootcause.py; Amendment 16)`
- **gap control (original positions), Qwen3-0.6B**: excess over sink +0.023 [+0.011, +0.034]; fixed window minus gap -0.011 [-0.028, +0.007]  
  _source_: `results/exp09b_summary.csv (Amendment 17)`
- **rotating window root cause, Qwen3-1.7B**: excess over sink control: as shipped +0.147 [+0.015, +0.278], sink mask fixed -0.080 [-0.111, -0.048]; fixed vs full cache -0.013; share removed 154%  
  _source_: `results/exp09b_summary.csv (analysis/window_rootcause.py; Amendment 16)`
- **gap control (original positions), Qwen3-1.7B**: excess over sink -0.002 [-0.019, +0.016]; fixed window minus gap -0.078 [-0.113, -0.046]  
  _source_: `results/exp09b_summary.csv (Amendment 17)`
- **one-token prefill, Llama-3.2-1B**: windows [0, 4, 8, 12, 16]: max |one-token - fixed| 0.0012; one-token - gap +0.147  
  _source_: `results/exp09d_summary.json (Amendment 17b)`

## Prefill-chunk recipe (Sec. V)

- **extractor ctx 8192: 8-bit chunk 256 vs 16-bit chunk 2048**: peak 0.63 vs 0.80 GiB (-21%), steady KV 0.14 vs 0.26, TTFT 3.31 vs 1.46 s (+127%)  
  _source_: `results/exp08_kv8_prefill.csv`
- **reasoner ctx 8192: 8-bit chunk 256 vs 16-bit chunk 2048**: peak 1.07 vs 1.62 GiB (-34%), steady KV 0.62 vs 1.16, TTFT 10.32 vs 6.44 s (+60%)  
  _source_: `results/exp08_kv8_prefill.csv`
- **reasoner ctx 16384: 8-bit chunk 256 vs 16-bit chunk 2048**: peak 2.09 vs 2.69 GiB (-22%), steady KV 1.22 vs 2.29, TTFT 29.88 vs 15.69 s (+90%)  
  _source_: `results/exp08_kv8_prefill.csv`
- **router ctx 8192: 8-bit chunk 256 vs 16-bit chunk 2048**: peak 1.01 vs 1.47 GiB (-32%), steady KV 0.48 vs 0.90, TTFT 3.46 vs 1.25 s (+178%)  
  _source_: `results/exp08_kv8_prefill.csv`
- **summarizer ctx 8192: 8-bit chunk 256 vs 16-bit chunk 2048**: peak 1.03 vs 1.43 GiB (-28%), steady KV 0.48 vs 0.90, TTFT 4.45 vs 2.48 s (+80%)  
  _source_: `results/exp08_kv8_prefill.csv`
- **mechanism fit**: R^2 0.946 over 20 points  
  _source_: `results/kv8_mechanism.csv`
- **recipe quality dNLL @chunk 256**: extractor +0.0004 [-0.0010,+0.0017]; reasoner +0.0037 [-0.0013,+0.0091]; router +0.0089 [-0.0066,+0.0261]; summarizer +0.0196 [+0.0068,+0.0320]  
  _source_: `results/recipe_quality_nll.csv`
- **recipe MMLU @chunk 256**: router +0.020 (p=0.39); extractor +0.000 (p=1.00); summarizer +0.010 (p=0.66); reasoner -0.003 (p=1.00)  
  _source_: `results/exp07_mmlu_summary_step256.csv`

## Predictor (Sec. VI)

- **analytic (controller)**: median |err| 0.101 GiB, p95 0.391, n=4777  
  _source_: `results/footprint_predictor_eval.csv`
- **learned (this study)**: median |err| 0.018 GiB, p95 0.146, n=4777  
  _source_: `results/footprint_predictor_eval.csv`

## Held-out hardware policies (Sec. VII, Table III)

- **edf_cap2**: SLO 0.621 / 0.264; delta -0.245 [-0.308,-0.178], below unmanaged in 5/5 seeds  
  _source_: `results/raw/exp03_heldout_hw_merged/cells.csv`
- **fixedkv8**: SLO 0.831 / 0.555; delta +0.006 [-0.013,+0.025], below unmanaged in 2/5 seeds  
  _source_: `results/raw/exp03_heldout_hw_merged/cells.csv`
- **load_on_demand**: SLO 0.654 / 0.498; delta -0.111 [-0.164,-0.068], below unmanaged in 5/5 seeds  
  _source_: `results/raw/exp03_heldout_hw_merged/cells.csv`
- **pressure_aware**: SLO 0.682 / 0.354; delta -0.169 [-0.224,-0.115], below unmanaged in 5/5 seeds  
  _source_: `results/raw/exp03_heldout_hw_merged/cells.csv`
- **pressure_aware_tuned**: SLO 0.710 / 0.385; delta -0.140 [-0.192,-0.088], below unmanaged in 5/5 seeds  
  _source_: `results/raw/exp03_heldout_hw_merged/cells.csv`
- **static_partition**: SLO 0.822 / 0.546; delta -0.003 [-0.043,+0.030], below unmanaged in 2/5 seeds  
  _source_: `results/raw/exp03_heldout_hw_merged/cells.csv`
- **unmanaged**: SLO 0.811 @0.6 req/s, 0.563 @0.9  
  _source_: `results/raw/exp03_heldout_hw_merged/cells.csv`
- **window4096**: SLO 0.827 / 0.569; delta +0.010 [-0.026,+0.047], below unmanaged in 2/5 seeds  
  _source_: `results/raw/exp03_heldout_hw_merged/cells.csv`
- **synthetic cold-page p99: evict models**: 0.043 vs 3.638 ms; delta -3.59 [-4.06,-2.76], 5/5 seeds  
  _source_: `same`
- **synthetic cold-page p99: 8-bit KV**: 2.122 ms; delta -1.52 [-2.81,-0.41], 4/5 seeds, p=0.125  
  _source_: `same`
- **SLO-definition sensitivity**: controller delta range -0.140 to -0.045 over 9 definitions; gate2 win in 0  
  _source_: `results/sensitivity_slo.csv`

## Study B (Sec. VII)

- **ar_tuned**: SLO 0.850, app-launch p50 0.853 s, p95 1.145 s  
  _source_: `results/raw/exp03_studyB_heldout/cells.csv`
- **ar_tuned_kv8**: SLO 0.866, app-launch p50 0.840 s, p95 1.036 s  
  _source_: `results/raw/exp03_studyB_heldout/cells.csv`
- **lod_3.6**: SLO 0.868, app-launch p50 0.845 s, p95 1.035 s  
  _source_: `results/raw/exp03_studyB_heldout/cells.csv`
- **unmanaged**: SLO 0.950, app-launch p50 0.839 s, p95 0.974 s  
  _source_: `results/raw/exp03_studyB_heldout/cells.csv`
- **idle control (no stack)**: app-launch p50 0.767 s, p95 0.795 s, n=4  
  _source_: `same`
- **ar_tuned vs unmanaged (slo_attain)**: -0.101 [-0.133,-0.071], neg/pos 8/0 of 8 seeds, p=0.0078  
  _source_: `same`
- **ar_tuned vs unmanaged (c_on_p95)**: +0.171 [+0.056,+0.315], neg/pos 1/7 of 8 seeds, p=0.0156  
  _source_: `same`

## Simulator validation (Sec. VII)

- **validation**: 35 cells, 1844 requests; Spearman median 0.917 (min 0.588); MdAPE TTFT 0.252, e2e 0.117; p95 ratio 0.46-1.53  
  _source_: `results/sim_validation_all.csv`
- **simulated crash regime**: static_partition SLO 0.874 worst 0.086 crash 0.050; unmanaged SLO 0.874 worst 0.086 crash 0.050; window4096 SLO 0.874 worst 0.086 crash 0.050; pressure_aware_tuned SLO 0.866 worst 0.544 crash 0.000; fixedkv8 SLO 0.838 worst 0.086 crash 0.058; edf_cap2 SLO 0.805 worst 0.509 crash 0.000; pressure_aware SLO 0.778 worst 0.175 crash 0.000; load_on_demand SLO 0.677 worst 0.493 crash 0.000  
  _source_: `results/sim_heldout_conv_r0.45_pooled.csv`

<!-- BEGIN AMENDMENTS 18-19 -->

## Shielding robustness and coverage (Sec. IV; POST HOC, Amendment 18)

- **all-request pressure terms (read as confounding, not interpreted)**: warning -3.0% [-4.6, -1.5], critical -9.0% [-14.4, -4.2] (critical in 0.7% of requests)  
  _source_: `results/pooled_shielding_summary.json`
- **S2 cell fixed effects, solo warning**: +1.79% [+1.17, +2.56], 142 cells, 2312 solo decodes  
  _source_: `results/shielding_robustness.json (analysis/shielding_robustness.py)`
- **S3 stratified permutation**: observed +2.30%, one-sided p = 0.0001 (103 strata, 10000 permutations)  
  _source_: `same`
- **S5 equivalence margin +-5%**: warning 90% CI [+1.47, +2.70]; critical 90% CI [-2.04, +1.91]; equivalent: True  
  _source_: `same`
- **S1 solo-decode median ratio by peak wired band (GiB)**: <8: 0.971 (n=2694); 8-10: 0.982 (n=763); 10-12: 0.990 (n=119); 12-13: 0.987 (n=13); 13-14: 0.992 (n=8); >=14: n=2 (not evaluated)  
  _source_: `same`
- **S4 tail: p95 ratio, pressure over normal**: 1.072 [1.045, 1.099] (462 vs 2375 decodes)  
  _source_: `same`
- **S6 coverage at high wired memory**: cells >=13 GiB: 17; >=14: 3 (6 requests); >=14.5: 1 (2 requests); highest completed 14.814 GiB  
  _source_: `same`

## Wired-memory crash model in the simulator (Sec. VII; SIMULATION, Amendments 19/19b)

- **fitted executing-wired scale s (fitted ONLY on 5 unmanaged cells, load 1.0, ballast 4)**: 0.71; uncalibrated error on those cells +2.38 GiB  
  _source_: `results/wired_sim_calibration.json (analysis/validate_wired_sim.py)`
- **V1_unmanaged_load1.5 (pre-registered limits: mean signed within +-0.5, mean abs <= 0.75 GiB)**: 5 cells; mean signed +0.003, mean abs 0.271 GiB; passes: True; uncalibrated mean +2.51  
  _source_: `same`
- **V2_ballast5_admission_policies (pre-registered limits: mean signed within +-0.5, mean abs <= 0.75 GiB)**: 10 cells; mean signed -0.663, mean abs 0.724 GiB; passes: False; uncalibrated mean +1.22  
  _source_: `same`
- **V3_all_other_ballast4 (pre-registered limits: mean signed within +-0.5, mean abs <= 0.75 GiB)**: 60 cells; mean signed -0.384, mean abs 0.547 GiB; passes: True; uncalibrated mean +1.66  
  _source_: `same`
- **all validation sets pass**: False -> the wired-crash simulation is not used quantitatively  
  _source_: `same`

## Second platform: rotating-window replication on Linux / NVIDIA / MLX CUDA backend (Sec. V-E; Amendment 20; NOT an Apple device)

- **Qwen3-0.6B: window NLL here vs Mac; fixed; stock excess**: r(full)=0.9999; window 3.418 vs 3.404 (+0.014); fixed 2.909 vs 2.903 (+0.006); excess +0.524 vs +0.512  
  _source_: `results/second_platform/window_replication.json (analysis/second_platform_window.py)`
- **Llama-3.2-1B: window NLL here vs Mac; fixed; stock excess**: r(full)=1.0000; window 4.147 vs 4.127 (+0.020); fixed 2.673 vs 2.672 (+0.001); excess +1.795 vs +1.775  
  _source_: `results/second_platform/window_replication.json (analysis/second_platform_window.py)`
- **Qwen3-1.7B: window NLL here vs Mac; fixed; stock excess**: r(full)=0.9996; window 2.927 vs 2.922 (+0.005); fixed 2.692 vs 2.696 (-0.004); excess +0.155 vs +0.147  
  _source_: `results/second_platform/window_replication.json (analysis/second_platform_window.py)`
- **Qwen3-4B: window NLL here vs Mac; fixed; stock excess**: r(full)=0.9998; window 2.432 vs 2.439 (-0.007); fixed 2.426 vs 2.420 (+0.005); excess -0.013 vs -0.002  
  _source_: `results/second_platform/window_replication.json (analysis/second_platform_window.py)`
- **R5 one-token prefill minus fixed window (Llama-3.2-1B, windows 0/4/8/12/16)**: mean +0.0005, max |d| 0.0019  
  _source_: `same`
- **pre-registered predictions P0, R1-R5**: {'P0': True, 'R1': True, 'R2': True, 'R3': True, 'R4': True, 'R5': True}  
  _source_: `same`

## Independent re-implementation of the KV-quality experiments (Sec. V-A; Amendment 21; PyTorch, RTX 3090, bf16 weights)

- **predictions Q0-Q6**: {'Q0': True, 'Q1': True, 'Q2': True, 'Q3': True, 'Q4': True, 'Q5': True, 'Q6': True}  
  _source_: `results/second_platform/kv_quality_replication.json (analysis/second_impl_kv_quality_summary.py)`
- **8-bit |dNLL| max / upper 95% bound max**: 0.012 / 0.021  
  _source_: `same`
- **4-bit dNLL at 8K here (Mac)**: Llama-3.2-1B-Instruct +0.110 (+0.194); Qwen3-0.6B +4.219 (+4.255); Qwen3-1.7B +3.337 (+3.616); Qwen3-4B +0.224 (+0.280)  
  _source_: `same`
- **4-bit ratio here/Mac over 8 cells**: 0.57-0.99; smallest lower bound 0.068  
  _source_: `same`
- **MMLU diff8 / diff4 here (Mac diff4)**: Llama-3.2-1B-Instruct +0.010 / -0.050 (p4 0.053) (-0.023); Qwen3-0.6B +0.007 / -0.083 (p4 0.008) (-0.087); Qwen3-1.7B +0.003 / -0.030 (p4 0.289) (-0.057); Qwen3-4B +0.003 / -0.030 (p4 0.035) (-0.007)  
  _source_: `same`
- **passkey accuracy at 8K, 16/8/4 bit (n=40; NO Mac counterpart)**: Llama-3.2-1B-Instruct 1.000/1.000/1.000; Qwen3-0.6B 1.000/1.000/0.000; Qwen3-1.7B 1.000/1.000/0.000; Qwen3-4B 1.000/1.000/0.975  
  _source_: `same`

## Why 4-bit KV collapses; per-channel keys (Sec. V-A; Amendment 24; PyTorch, bf16 weights)

- **predictions M1-M5, D1**: {'M1': True, 'M2': True, 'M3': True, 'M4': True, 'M5': True, 'D1': True}  
  _source_: `results/second_platform/kv_variants.json (analysis/second_impl_kv_variants_summary.py)`
- **Qwen3-0.6B dNLL at 8K: baseline 4-bit | k4v8 | k8v4 | sink16 | kchan**: +4.219 | +4.257 | -0.006 | +4.190 | -0.010  
  _source_: `same`
- **Qwen3-1.7B dNLL at 8K: baseline 4-bit | k4v8 | k8v4 | sink16 | kchan**: +3.337 | +3.328 | +0.007 | +3.275 | +0.013  
  _source_: `same`
- **Llama-3.2-1B-Instruct dNLL at 8K: baseline 4-bit | k4v8 | k8v4 | sink16 | kchan**: +0.110 | +0.103 | +0.006 | +0.090 | +0.006  
  _source_: `same`
- **Qwen3-4B dNLL at 8K: baseline 4-bit | k4v8 | k8v4 | sink16 | kchan**: +0.224 | +0.234 | +0.000 | +0.235 | -0.000  
  _source_: `same`
- **key-channel outlier ratio (largest/median per-channel max |key|)**: Llama-3.2-1B-Instruct 2.9; Qwen3-0.6B 15.1; Qwen3-1.7B 13.9; Qwen3-4B 7.4  
  _source_: `same`
- **passkey /40 at 8K (k4v8, k8v4, sink16, kchan)**: Llama-3.2-1B-Instruct 40, 40, 40, 40; Qwen3-0.6B 0, 40, 0, 40; Qwen3-1.7B 0, 40, 0, 40; Qwen3-4B 39, 40, 40, 40  
  _source_: `same`
- **Amendment 25: simulator vs hardware concurrency (REJECTED hypothesis)**: X1 0.13 of edf_cap2 cells below (needed 0.70); X2 mean diff +0.095; X3 Spearman 0.16 (p 0.18, n=75)  
  _source_: `results/sim_vs_hw_concurrency.json (analysis/sim_vs_hw_concurrency.py)`

## Wired-model cross-validation (Sec. VII; SIMULATION; Amendment 22) and statistics audit (Sec. III-F)

- **leave-one-policy-out pooled held-out error (80 cells)**: M1 signed -0.060, abs 0.530; M2 (per-process overhead) signed -0.060, abs 0.530; fitted c0 = 0.00, 0.00, 0.00, 0.00, 0.00, 0.00, 0.00  
  _source_: `results/wired_model_cv.json (analysis/wired_model_cv.py)`
- **percentile-bootstrap coverage of a nominal 95% interval**: n=5: bootstrap 0.833, t 0.948; n=8: bootstrap 0.882, t 0.951  
  _source_: `results/stats_audit.json (analysis/stats_audit.py)`
- **t 95% intervals, Table VI rows**: fixedkv8 [-0.024, +0.036]; window4096 [-0.049, +0.070]; static_partition [-0.063, +0.056]; load_on_demand [-0.188, -0.035]; edf_cap2 [-0.351, -0.140]; pressure_aware [-0.257, -0.082]; pressure_aware_tuned [-0.222, -0.058]  
  _source_: `same`
- **W0: wired model vs the two representable panics**: panic 1 15.313 vs 14.89 (+0.42); panic 3 14.367 vs 14.88 (-0.51); k = {'router': 1.326, 'extractor': 1.285, 'summarizer': 1.285, 'reasoner': 1.243}  
  _source_: `experiments/sim_wired_crash.py --check (results/exp12_wired_accounting.csv)`
<!-- END AMENDMENTS 18-19 -->
