# Findings log (facts only; each line states what supports it and its limits)

## F1  Ballast-0 pilot shows no model slowdown (Exp 01, results/raw/exp01_gate0_*)
Reasoner decode 24/30/40 ms/token at 2K/8K/16K ctx, no errors, no jitter. Host swap reached 2.06 GiB, pressure level 2:
the OS swapped other apps. Single ballast level -> Gate 1 INCONCLUSIVE.

## F2  KV quantization quality (Exp 04, 6 windows x 64 tokens, ctx 2048)
8-bit lossless on all 4 models (|dNLL| <= 0.017). 4-bit: dNLL +2.69 / +0.15 / +3.61 / +0.47 (0.6B/1B/1.7B/4B) -> fails the 0.05 bound.
Limit: 6 windows, one context length.

## F3  Isolated calibration (results/calibration.json, v2 with 12K point)
Prefill tok/s 8525 / 5641 / 3731 / 1479; weights 0.31 / 0.65 / 0.90 / 2.11 GiB; peak workspace ~0.5 GiB per model.

## F4  Prefill chunk size is NOT an effective memory knob (Exp 05, results/exp05_prefill_step.json)
Router workspace 0.56 -> 0.44 GiB and reasoner 0.52 -> 0.40 GiB going from step 2048 to 128, with TTFT +150% / +36%.
There is a ~0.4 GiB floor per resident model. Dropped as a controller rung. (My hypothesis that lm-head logits dominate was wrong.)

## F5  Simulator validated for contention only (analysis/validate_sim.py)
One hardware cell, 28 requests, 3 models, no memory pressure: Spearman(TTFT)=0.945, median abs error 12% (TTFT), 11.5% (e2e),
p95 TTFT sim 0.91 s vs hw 1.04 s. Says nothing about the cliff.

## F6  Sim sanity sweep (tuning seeds 1-3, hard-OOM overcommit, UNFITTED, not evidence)
Capacity 5.5 / 6.5 / 8.0 GiB, 0.5 req/s Azure-conv:
SLO unmanaged .88/.90/.91 vs pressure_aware .62/.81/.90; OOM kills 14/1/0 vs 0/0/0.
Reading: current controller trades throughput for safety and does NOT win on SLO in the sim; it only wins if overcommit is
costly on real hardware. Needs Gate 1 data to fit the overcommit model before tuning margin / max-defer.
Candidate fix to evaluate AFTER Gate 1: bound deferral (admit best-effort once the SLO deadline has passed), tune margin on seeds 1-3.

## F7  Single-target Gate 1, full ballast sweep (exp01_gate1_degraded, esc_b3..b7, cliff_uncensored; 4 models resident, target = reasoner)
Ballast 0-5 GiB at ctx 2K/8K/16K: TTFT and decode latency are flat (2K 1.25 s, 8K 6.0 s, 16K 14.9-15.3 s; decode 22/30/39 ms/token) even though
free RAM fell to ~0.5 GiB and swap grew to +4.2 GiB. Ballast 6 GiB / 16K: TTFT 16.9 s (+13%), decode max 124 ms vs ~44 ms, pressure level 2.
Ballast 7 GiB / 8K: no slowdown, pressure level 4 (critical). Limits: 2 reps per cell, one machine, user apps running in the background.

## F8  Ballast 7 GiB / 16K ctx KERNEL-PANICKED the Mac (overnight, ~00:52 IST)
`watchdog timeout: no checkins from watchdogd in 91 seconds`, wired ~14.9 GiB of 16 GiB; machine rebooted; background pipeline died; ~10 h of planned
compute lost. Recorded in results/known_failures.json. There is no gradual latency cliff on this device: models survive with heavy swap up to
demand/capacity rho~1.07 (b6/16K: rho 1.06 survived; b7/8K: rho 1.07 survived) and the OS fails at rho~1.28. Crash threshold between is unknown.
Caveat: ballast is mlock-wired (cannot be compressed/swapped), which is harsher than a physically smaller RAM.

## F9  Unified-memory shielding
MLX wires GPU buffers, so under pressure macOS compresses/swaps OTHER processes first (swap +4 GiB, compressor spikes) while the model's latency stays flat.
Consequence for the paper: the cost of overcommit is collateral damage to co-resident apps + sudden OS-level failure, not model slowdown.
The foreground "victim" probe (umsched/victim.py) is the planned (exploratory, Amendment 2) measure of that collateral damage.

## F10  Compute-only load check (simulator, capacity 30 GiB, unmanaged): SLO 1.00 / 0.97 / 0.92 / 0.82 / 0.57 at 0.2 / 0.3 / 0.45 / 0.6 / 0.9 req/s.
Peak stack demand ~5.7-6.8 GiB. So at memory-safe ballast levels a loaded stack is GPU-bound, and any policy gain there is scheduling, not memory management.

## F11  Simulated high-pressure regime (tuning seeds 1-3, Azure-conv 0.45 req/s, crash modelled as whole-machine loss; results/sim_tune_conv_r0.45.csv)
Unmanaged: 0.92 SLO when capacity is adequate, 0.60-0.66 when the crash threshold is hit. edf_cap2 never crashed (0.875 everywhere). The first version of
pressure_aware trailed edf_cap2 at low capacity (0.70-0.78). A parameter grid on tuning seeds follows (results/sim_tune_pa_grid.csv).
SIMULATION, not measurement.

## F12  Gate 1b (concurrent Azure-conv load, 0.6 req/s, 4 models resident, seed 1, unmanaged) -- results/raw/exp03_gate1b
Ballast 0 / 3 / 5 GiB: SLO 0.882 / 0.882 / 0.894, TTFT p95 2.64 / 2.61 / 2.56 s, no errors, no aborts. No concurrent slowdown or failure up to ballast 5.
Pressure reached level 4 (critical) at ballast 5, swap +3.4 GiB, avail min 0.61 GiB.
Exploratory victim probe (2 GiB cold + 64 MiB hot working set): cold-access p99 0.010 ms idle -> 2.68 ms (b3) / 3.65 ms (b5); hot p99 0.008 -> 0.032 ms (b3) / 0.382 ms (b5).
Single seed, single victim definition: exploratory (Amendment 2). The collateral damage is real but ms-scale per page touch.

## F13  Known sim-vs-hardware mismatch in the frozen controller (documented, NOT fixed because the controller is frozen)
PressureAware adds `pressure_margin_gib` (1 GiB) whenever the OS pressure level >= 2 or swap-out rate > 0. The simulator sets swap-out rate 0 and pressure 2 only above 90% occupancy,
so the tuned margin (-0.2 GiB) behaves like ~+0.8 GiB on hardware whenever macOS reports "warn" or swaps. Expect the hardware controller to defer more than the simulator predicts.
The committed-footprint term also double-counts partially materialised prefill KV (conservative).

## F14  OFFICIAL held-out hardware result (seeds 11-15 x loads 0.6/0.9 req/s, ballast 4 GiB, victim on; results/raw/exp03_heldout_hw; 80 cells, 0 aborts, 0 errors)
Controller = frozen v2 (PREREGISTRATION Amendments 4-6). SLO attainment pooled over 10 (seed, load) pairs, paired vs unmanaged (exact Wilcoxon):
unmanaged 0.687 | fixedkv8 +0.006 (ns) | static_partition -0.001 (ns) | window4096 +0.001 (ns) | load_on_demand -0.111 (p=.004) | edf_cap2 -0.245 (p=.004)
| pressure_aware (default) -0.170 (p=.002) | pressure_aware_tuned (v2) -0.140 [95% CI -0.189, -0.093] (p=.002).
GATE 2 = FAIL (best baseline fixedkv8 0.693 vs controller 0.547). Preregistered consequence: characterization + safety paper, NO controller-win claim.
Mechanism: in the memory-shielded regime the controller defers/sheds (9-10 shed requests) for no memory benefit (see F13); its p95 TTFT is lower (13.0 s vs 18.2 s) only because it drops/delays the hardest requests.
The regime is compute-bound (SLO 0.81 at 0.6 req/s, 0.56 at 0.9 req/s for unmanaged).

## F15  Collateral damage (exploratory victim probe, same 80 cells; cold-access p99 ms, paired vs unmanaged, 10 pairs)
unmanaged 3.64 | fixedkv8 2.12 (-1.52, p=.006) | load_on_demand 0.043 (-3.59, p=.002, i.e. -99%) | tuned controller 3.42 (ns) | edf_cap2 3.25 (ns).
Two cheap levers reduce collateral damage: 8-bit KV (no SLO cost, dNLL <= 0.017) and a smaller resident weight set (SLO -0.11, p95 TTFT +65%).
Admission control did not reduce it because weights (3.97 GiB) dominate the footprint in this workload.

## F16  Ballast-5 safety demonstration (admission-controlled policies only; results/raw/exp03_heldout_hw_b5; seeds 11-15, 0.6 req/s)
edf_cap2 SLO 0.594, tuned controller 0.707; 0 errors, 0 aborts, wired max 13.6 GiB (b4 cells: 13.0), swap peak 2.8 GiB. No panic. Unmanaged was NOT run at ballast 5 (Amendment 3).

## F17  Bug in the window baselines (found 2026-10-05 ~16:30): Llama-3.2-1B (extractor) defines `make_cache`, so mlx_lm's `max_kv_size` was silently IGNORED
Consequence: window4096 and static_partition were no-ops for the extractor in every cell already run (exp03_heldout_hw, quality suite rows for extractor windows: dNLL exactly 0.000).
Qwen3 models were unaffected (RotatingKVCache applied). Fix: explicit RotatingKVCache(keep=4) in umsched/worker.py and experiments/exp04_quality.py.
Rerun: scripts/pipeline_phase5.sh (extractor window quality + window4096/static_partition held-out cells -> exp03_heldout_hw_fixwin). Original cells are kept; the fixwin cells supersede them for these two policies.

## F18  Quality suite (20-40 windows, ctx 2048 and 8192; results/quality_table.csv)
8-bit KV: |dNLL| <= 0.014 on all four models, upper CI <= 0.021 (< 0.05 bound). 4-bit KV: +0.15 (extractor) / +0.28-0.51 (reasoner) / +3.0-4.3 (router) / +3.6 (summarizer): fails everywhere.
Windows (Qwen only, extractor pending rerun): router +0.55-0.58 (fails), summarizer +0.09 (2048) / +0.21 (4096) with wide CIs, reasoner -0.03 / +0.02 (CI includes 0, upper CI > 0.05).

## F19  Simulated crash regime, held-out seeds 11-18 (frozen controller v2; SIMULATION; 5 capacities x 3 crash thresholds x 8 seeds; results/sim_heldout_*_pooled.csv)
Azure-conv 0.45 req/s: pooled SLO unmanaged 0.874 (5.0% of runs crash, worst scenario 0.086) | controller v2 0.866 (0% crashes, worst 0.544) | edf_cap2 0.805 | fixedkv8 0.838 (5.8% crash)
| load_on_demand 0.677. Controller vs edf_cap2: +0.061, better in 15/15 scenarios (exact Wilcoxon min p = 0.0078); vs unmanaged -0.0085 on average (worse in 14/15 scenarios, better only where unmanaged crashes).
Azure-code 0.45 req/s (extremely bursty; overloaded for every policy, SLO ~0.33-0.36): unmanaged crashes in 21.7% of runs, controller 3.3%, pressure_aware 0%; SLO differences within +-0.03 (not significant).
Reading: the admission controller buys crash safety at ~1 SLO point and clearly beats a plain concurrency cap, but only in a regime that was NOT run on hardware (unmanaged would risk a kernel panic).
The simulator cannot show any advantage of the wired-aware variant (it has no "available RAM pollution"); that comparison is hardware-only (phase 4).

## F20  EXPLORATORY phase 4 (post-hoc designs, fresh seeds 21-25, ballast 4 GiB, 0.6 req/s, victim on; results/raw/exp03_explore_b4; n=5 per policy, descriptive only)
SLO (mean, bootstrap CI): unmanaged 0.817 [0.74, 0.90] | controller v2 0.772 | pa_wired_14 0.775 | pa_wired (w_cap 14.5) 0.621 [0.33, 0.82] | lod_3.6 0.743 | lod_3.2 0.663 | lod_2.8 0.633 | lod_2.4 0.569.
Amendment-7 hypothesis (gating on wired instead of available RAM recovers the lost SLO) is NOT supported: pa_wired_14 equals v2 (-0.042 vs unmanaged), and pa_wired with w_cap 14.5 was worse:
in seed 23 it tripped the swap-cap safety abort (swap peak 5.1 GiB, 3/45 requests completed -> SLO ~0), i.e. my evidence-based cap (14.5 GiB, between the highest survived 14.81 and the panic ~14.9) is
too loose in practice: wired near the cap coincides with swap storms. Safe wired cap on this device is <= ~14.0 GiB. Ballast-5 runs of both variants (seeds 21-23): no abort, SLO 0.78 / 0.77.
Residency sweep (load_on_demand weight budgets 3.6 / 3.2 / 2.8 / 2.4 GiB): victim cold-access p99 3.20 ms (unmanaged) -> 0.49 / 0.44 / 0.80 / 0.07 ms, SLO -0.075 / -0.154 / -0.184 / -0.248 vs unmanaged;
p95 TTFT 8.5 / 9.5 / 12.6 / 14.8 s vs 6.1 s. Best trade-off in this sweep: budget 3.6 GiB (~-85% collateral stalls for -7.5 SLO points). 5 seeds, single load: descriptive.

## F21  Interpretation (what the evidence supports so far)
(1) Unmanaged multi-model SLM stacks on a 16 GiB unified-memory Mac are shielded from slowdown and fail suddenly (OS panic) near demand/capacity ~1.1-1.3;
(2) before that point the cost is collateral stalls for co-resident apps (exploratory probe); (3) admission control on top of this stack does not improve SLO in the safe regime (Gate 2 FAIL) and its crash-avoidance value is only shown in simulation;
(4) the cheapest levers for collateral damage are model residency (large effect, SLO cost) and 8-bit KV (small effect, no SLO cost; but PEAK memory goes up, exp06 pending).

## F22  Footprint-predictor study (Amendment 9; analysis/footprint_predictor.py; train: gate1b + explore + exp01 = 2,873 requests, test: exp03_heldout_hw = 4,777 requests, never used for fitting)
Peak memory per request (weights included). Analytic model used by the frozen controller: median |err| 0.101 GiB, p95 0.391, under-prediction p95 0.157.
Learned per-(model, KV bits) polynomial (degree chosen by 5-fold CV on TRAIN only; all chose degree 2): median 0.018 GiB (5.6x better), p95 0.146 (2.7x better), under-prediction p95 0.087;
better than analytic for every model and both KV precisions. Caveats: one machine/session; 8-bit KV had <20 training requests per model so 16-bit parameters were used as fallback for 8-bit
(still median 0.018, p95 0.161 on the 666 held-out 8-bit requests); no concurrency/ballast effect modelled (workers are separate processes).

## F23  Window baselines after the cache fix (phase 5; exp03_heldout_hw_fixwin, merged table in exp03_heldout_hw_merged)
Hardware (seeds 11-15, loads 0.6/0.9): window4096 and static_partition are still statistically indistinguishable from unmanaged on SLO (SLO 0.827/0.569 and 0.822/0.546 vs 0.811/0.563),
because few requests exceed the window (frac_truncated 0.0-0.016). Quality on the Llama extractor with a working rotating cache (20 windows, ctx 8192):
dNLL +1.74 (window 2048, CI 1.51-1.97) and +1.76 (window 4096, CI 1.54-2.00) -- large, and nearly independent of window size, which is unexpected for genuine context loss.
It may indicate a Llama / RotatingKVCache interaction in mlx-lm rather than real information loss; NOT investigated further. Qwen3 windows: router +0.55, summarizer +0.09/+0.21, reasoner ~0 (CI includes 0).
Conclusion: window-type baselines are cheap but unsafe for quality on at least one model; they cannot be recommended without per-model validation.

## F24  CORRECTION to F15/F21: 8-bit KV is NOT a peak-memory lever in MLX (exp06, isolated, one model resident, 2 reps; results/exp06_kv_memory.csv)
Peak memory above weights, 16-bit -> 8-bit KV: ctx 2048 unchanged (0.55-0.87 GiB); ctx 8192: router 1.47 -> 2.27, extractor 0.80 -> 2.66, summarizer 1.43 -> 1.79, reasoner 1.62 -> 2.97 GiB.
TTFT at 8192: router 1.23 -> 2.9 s, extractor 1.5 -> 3.4 s, summarizer 2.55 -> 4.1 s, reasoner 6.4 -> 10.7 s (1.6-2.3x slower). Cause (not isolated): quantization runs after each prefill chunk and creates
transient copies; quantized prefill attention is slower. Steady-state (post-request) memory was NOT measured, so a smaller resident KV after prefill is untested.
Consequences: (1) the frozen controller's 8-bit "downshift" rung raises peak memory exactly for the long prompts it targets (a plausible contributor to its Gate-2 failure; the controller was not re-run);
(2) the F15 statement that 8-bit KV "cuts collateral stalls 42% at no SLO cost" holds only for the short-prompt Azure-conv mix (few prompts > 3K tokens) and must not be generalised; the mechanism for that reduction is unexplained.
The analytic footprint model that assumed 8-bit halves memory is wrong for peak memory (F22 learned predictor uses 16-bit parameters for 8-bit requests).

## F25  Task accuracy under KV precision (exp07: MMLU 5-shot, 300 questions, ~1.5K-token prompts, cache quantized after each prefill chunk and during decode; paired exact McNemar; results/exp07_mmlu_summary.csv)
8-bit KV vs 16-bit: router +0.013 (p=.42), extractor -0.003 (p=1.0), summarizer +0.013 (p=.22), reasoner -0.003 (p=1.0): no detectable accuracy change on any model.
4-bit KV: router -0.087 (p=.010), summarizer -0.057 (p=.053), extractor -0.023 (p=.40), reasoner -0.007 (p=.82): damaging for the small models, mild for the 4B reasoner.
8-bit KV is therefore QUALITY-safe (NLL and MMLU) but not memory- or latency-safe at long context (F24). Limit: 300 questions, 16-bit accuracies 0.41-0.63.
F24 addendum: decode is FASTER with 8-bit KV at 8K context (ms/token: router 11.7 -> 8.0, extractor 11.4 -> 8.7, summarizer 17.1 -> 13.2, reasoner 29.7 -> 28.5; ~4-31%) and ~equal at 2K.
So 8-bit KV trades slower prefill and higher prefill peak for faster decode; net effect depends on the prompt/generation mix.

## F26  Study B tuning (seeds 1-3, load 0.45 req/s, ballast 3 GiB + 4 GiB foreground pulse, probe = Python data-app launch; results/raw/exp03_studyB_tune)
Unmanaged: app-launch latency pulse-OFF p50 0.831 s / p95 0.907 s, pulse-ON p50 0.829 s / p95 0.939 s -> the foreground pulse + running stack does NOT measurably slow a real application launch
(p50 identical, p95 +3.5%). Stack SLO unmanaged 0.910 (ON 0.892, OFF 0.918). All six AR configs have NEGATIVE pulse-ON latency reduction vs unmanaged (-1.7% ... -23.6%) and lower SLO (-0.045 ... -0.117).
Selection rule picked ar_b3.6_x10 (only config with SLO loss <= 0.05: -0.045); frozen 19:32:57, before the first held-out cell (19:42:18). Premise check: with ~zero baseline harm, H-B (AR cuts foreground latency >= 30%) cannot hold;
the preregistered held-out run is completed anyway for the record and to quantify the stack's effect on app latency against the idle control.
Caveat on the probe: it relaunches every ~1 s, so its file-backed libraries stay hot in page cache; a cold launch after minutes idle (a real user's case) was not measured. On an NVMe-SSD Mac,
re-reading evicted file pages is fast, which likely also limits the real-world impact. The synthetic cold-page probe (F15) shows ms-scale stalls on compressed pages that do not translate into app-level slowdowns here.

## F27  Study B ran with ONE 40 s foreground pulse per 120 s cell, not two (my bug; PREREGISTRATION Amendment 8d)
pulse.csv shows off@0, on@20, off@60 then the child died (mmap.close() with a live numpy view). ~21 ON-window probe samples per cell. Same schedule for tuning and held-out cells and all policies.
Fix applied only after Study B finished; any rerun with the intended two-pulse schedule would be a new, separately labelled study.

## F28  Study B held-out verdict (pre-registered, seeds 31-38 x loads 0.45/0.30 req/s = 16 pairs; ballast 3 GiB + one 40 s 4 GiB foreground pulse; probe = Python data-app launch; results/raw/exp03_studyB_heldout)
H-B NOT SUPPORTED: (a) FAIL: adaptive residency (frozen ar_b3.6_x10) pulse-ON app-launch p95 1.145 s vs 0.974 s unmanaged = +17.7% WORSE (exact p=0.004), not the required -30%;
(b) FAIL: stack SLO 0.850 vs 0.950, paired dSLO -0.101 (95% CI -0.139, -0.069), lower bound far below -0.07; (c) FAIL: vs static residency lod_3.6 dSLO -0.018 (AR 0.850 vs 0.868) and AR's latency change (-17.7%) is worse than lod_3.6's (-6.7%).
Secondary: ar_tuned_kv8 SLO 0.866 (dSLO -0.085), p95 1.036 s (+6.9% worse than unmanaged). lod_3.6 SLO 0.868, p95 1.035 s. No aborts, no probe failures.
Idle control (pulse only, no stack; 4 cells): app launch p50 0.767 s / p95 0.795 s. With the stack running (unmanaged) pulse-OFF p50 0.838 s, pulse-ON p50 0.839 s, pulse-ON p95 0.974 s:
the stack adds ~+9% median (+0.07 s) and ~+22% p95 to a real app launch, while the foreground memory pulse itself adds nothing measurable (ON == OFF). The small effect is therefore not memory-driven here (likely CPU/GPU contention).
Deviation: one 40 s pulse per cell, not two (F27 / Amendment 8d). Bug fixed after the run; regression test added (tests/test_basics.py::test_pulse_runs_the_full_schedule).

## F29  Hardware knob self-check (experiments/selfcheck_knobs.py; results/selfcheck_knobs.json): PASS (0 failures)
All four models: rotating window bounded (1024), kv_bits=8 yields QuantizedKVCache, EOS ban gives exactly max_tokens, unloading frees 100% of weight memory. Through the real worker, a 1024-token window lowers the extractor's peak on a 12K prompt (1.53 -> 1.40 GiB).

## F30  8-bit KV + small prefill chunk is a real memory saver (exp08; results/exp08_kv8_prefill.csv; one model resident, 2 reps)
Hypothesis from F24 CONFIRMED: with 8-bit KV, peak memory above weights scales with the prefill chunk (non-fused quantized attention materialises ~chunk x context scores); 16-bit (fused attention) is insensitive.
8K prompt, peak above weights (GiB), 16-bit -> 8-bit at chunk 2048 / 1024 / 512 / 256: reasoner 1.62 -> 2.97 / 2.34 / 1.51 / 1.07; router 1.47 -> 2.27 / 1.37 / 0.94 / 1.01; summarizer 1.43 -> 1.79 / 1.42 / 0.96 / 1.03;
extractor 0.80 -> 2.66 / 1.84 / 0.99 / 0.63. 16K reasoner: 2.69 -> 5.55 / 4.22 / 2.91 / 2.09. Steady KV after the request (8-bit vs 16-bit, any chunk): reasoner 0.62 vs 1.16, 1.22 vs 2.29 (16K), router 0.48 vs 0.90,
summarizer 0.48 vs 0.90, extractor 0.14 vs 0.26 GiB (-47%). Cost: TTFT at chunk 256 vs 16-bit: reasoner 8K 10.3 vs 6.4 s (+60%), 16K 29.9 vs 15.7 s (+90%); router 3.5 vs 1.3 s; extractor 3.3 vs 1.5 s.
Decode: 8-bit faster 0-30% at 8K (router 8.2 vs 11.7 ms, extractor 8.8 vs 11.7, summarizer 14.6 vs 17.0), equal for the reasoner and at 16K.
Net: chunk 256 gives -22..-31% peak and -47% steady KV at 8K-16K for all four models, at +50-90% TTFT. Chunks < 256 not tested. Quality at chunk 256 NOT yet verified (next).

## F31  Sensitivity of the held-out hardware conclusions to the SLO definition (analysis/sensitivity_slo.py; results/sensitivity_slo.csv)
K (x isolated prefill) in {2,3,5} x floor multiplier in {0.5,1,2} = 9 definitions. Frozen controller v2 vs unmanaged (10 pairs): paired difference between -0.045 and -0.140 in every definition, exact p <= 0.0078;
Gate-2 win criterion (+0.15 over best baseline) fails in all 9. EDF+cap2 is worse than unmanaged in all 9 (-0.117 .. -0.273, p <= 0.004); model eviction worse in all 9 (-0.046 .. -0.156).
Fixed 8-bit KV stays within about +-0.01 of unmanaged. The negative controller result is therefore not an artefact of the SLO definition.

## F32  CORRECTION of statistics in F14/F15/F28/F31 (PREREGISTRATION Amendment 11): seeds, not (seed, load) pairs, are the independent units
Hardware held-out, SLO diff vs unmanaged over 5 seeds (loads averaged): controller v2 -0.140 [-0.192,-0.088] 5/5 seeds below (exact p=0.0625, the minimum attainable); default controller -0.169 [-0.224,-0.115] 5/5;
EDF+cap2 -0.245 [-0.308,-0.178] 5/5; evict models -0.111 [-0.164,-0.068] 5/5; fixed 8-bit KV +0.006 [-0.015,+0.025] (2/5 below, p=0.625); window +0.010 [-0.026,+0.047]; static partition -0.003 [-0.043,+0.030].
Victim cold p99: evict models -3.59 ms [-4.06,-2.76] 5/5; fixed 8-bit KV -1.52 [-2.81,-0.39] 4/5 (p=0.125, not significant); EDF -0.39 [-0.65,-0.15] 5/5; controller -0.22 [-1.11,+0.68] n.s.
SLO-variant sensitivity: controller below unmanaged in 5/5 seeds in 8 of 9 variants, 4/5 in K=2 x floor 0.5. Study B (8 seeds): SLO -0.101 (8/8 seeds, p=0.0078), app-launch p95 +0.171 s (7/8, p=0.0156), AR vs static residency n.s.
The earlier pooled p-values (0.002 etc.) must not be quoted.

## F33  Second kernel panic (2026-10-05 23:02): recipe check "8-bit KV, chunk 2048, ballast 5 GiB, 16K prompt" (my design error, PREREGISTRATION Amendment 10c)
Exp08 had already predicted +2.9 GiB more peak memory than the 16-bit run for that cell. Only the 8K cell of that configuration finished. Evidence: panic-full-2026-10-06-113322; known_failures.json entry 2.
It is also an (unplanned) confirmation of F24: with 8-bit KV at the default chunk, a long prompt can push the machine over the edge at a ballast level where 16-bit KV survives.
Quality of the recipe (8-bit KV, chunk 256, 8K ctx, 20 windows/model, 16-bit baseline recomputed at chunk 256): dNLL router +0.009, extractor +0.0003, summarizer +0.020, reasoner +0.004 (CIs computed in F34).
MMLU at chunk 256 (300 q, paired McNemar): router +0.020 (p=0.39), extractor 0.000 (p=1.0), summarizer +0.010 (p=0.66), reasoner -0.003 (p=1.0): no significant change.

## F34  Recipe numbers, exact (exp08 vs the 16-bit default chunk 2048; quality at chunk 256 in results/recipe_quality_nll.csv, MMLU in exp07_mmlu_summary_step256.csv)
8-bit KV, chunk 256: peak above weights 8K: router 1.01 vs 1.47 (-31%), extractor 0.63 vs 0.80 (-21%), summarizer 1.03 vs 1.43 (-28%), reasoner 1.07 vs 1.62 (-34%); reasoner 16K 2.09 vs 2.69 (-22%). Steady KV -47% everywhere.
CORRECTION to F30: TTFT cost at chunk 256 vs 16-bit chunk 2048 is +60% (reasoner 8K: 10.3 vs 6.4 s), +90% (reasoner 16K: 29.9 vs 15.7 s), +79% (summarizer 4.45 vs 2.48 s), +127% (extractor 3.3 vs 1.46 s), +177% (router 3.46 vs 1.25 s); not "+50-90%".
Decode at 8K: router 8.2 vs 11.7 ms/token (-30%), extractor 8.8 vs 11.65 (-24%), summarizer 14.6 vs 17.1 (-14%), reasoner 29.4 vs 29.9 (-2%); equal at 16K.
Quality at chunk 256 (dNLL, 20 windows, 8K ctx, bootstrap 95% CI): router +0.009 [-0.007,+0.026], extractor +0.0004 [-0.001,+0.002], summarizer +0.020 [+0.007,+0.032] (small but detectable), reasoner +0.004 [-0.001,+0.009]; all upper bounds < 0.05.
MMLU (300 q): +0.020 (p=.39), 0.000 (1.0), +0.010 (.66), -0.003 (1.0). NOT done: stack-level hardware confirmation of the lower wired peak (the planned cell panicked the machine for the wrong configuration, F33; the safe cell was not run).

## F35  MECHANISM of the 8-bit KV peak-memory penalty, verified in source and quantitatively (analysis/kv8_mechanism.py; results/kv8_mechanism.csv)
mlx_lm/models/base.py dispatches on `hasattr(cache, "bits")`: a quantized cache takes `quantized_scaled_dot_product_attention`, a composite that MATERIALISES the score tensor
(`scores = mx.quantized_matmul(...)`, then `mx.softmax(..., precise=True)`, then a second quantized matmul), while the 16-bit path uses the fused `mx.fast.scaled_dot_product_attention`, which never materialises it.
Predicted extra peak = bytes * n_q_heads * chunk * ctx - KV saving. Fitting the single scalar `bytes` over 20 points (4 models x {8K,16K} x 4 chunk sizes) gives 4.12 bytes per score element, R^2 = 0.946,
median |residual| 0.18 GiB. 4.12 matches the float32 of `precise=True` softmax predicted independently from the source. This explains why the penalty scales with the prefill chunk and vanishes at chunk 256,
and why models with 32 query heads (Llama-3.2-1B, Qwen3-4B) suffer more than 16-head models at the same context.

## F36  CORRECTION to F5: simulator validated across 35 unmanaged hardware cells (1,844 requests), not one (analysis/validate_sim_all.py; results/sim_validation_all.csv)
Honest numbers (alpha = 1.0, chosen over 0.75 by median end-to-end error): Spearman correlation of per-request TTFT median 0.917, WORST CELL 0.588; median absolute percentage error 25.2% for TTFT and 11.7% for
end-to-end latency; p95 TTFT ratio sim/hardware median 1.06 but ranging 0.46-1.53 across cells. The single cell quoted earlier (Spearman 0.945, TTFT error 12%) was the best of 35 and must not be quoted alone.
Consequence: the simulator reproduces request ORDERING well and median latency moderately, but its TAIL is unreliable (+-50%). Simulated SLO differences smaller than about 0.05 are within simulator error,
which covers the controller-vs-unmanaged gap (-0.0085) and is comparable to the controller-vs-edf_cap2 gap (+0.061). The crash-avoidance conclusion (a policy either does or does not cross the modelled threshold)
does not depend on latency tails and is more robust, but it still rests on an ASSUMED threshold.

## F37  Equivalence tests and detectable effect (analysis/equivalence.py; results/equivalence_tests.csv)
TOST against a +-0.05 SLO margin (half the pre-registered +0.15 win criterion), per-seed units, n=5:
fixed 8-bit KV is statistically EQUIVALENT to unmanaged (mean +0.006, 90% CI [-0.017,+0.029], TOST p=0.008); static partition equivalent (-0.004, [-0.049,+0.042], p=0.048);
window4096 CANNOT be declared equivalent at this margin (+0.010, [-0.035,+0.056], p=0.069) -- its between-seed spread is larger, so the honest statement is "no detectable difference, equivalence not established".
All four management policies are clearly NOT equivalent and are worse: eviction -0.111, controller v2 -0.140, default controller -0.170, EDF+cap2 -0.245 (TOST p > 0.95 in each case, i.e. firmly outside the margin).
Smallest difference the design resolves at 80% power: 0.040-0.141 SLO depending on the policy's between-seed spread, all below the pre-registered +0.15 criterion.
So the negative result is not a power failure: the design could have detected the effect it was pre-registered to look for.

## F38  RESOLUTION of F17/F23: the rotating-window penalty is an IMPLEMENTATION artifact, not information loss, and it is model-dependent (exp09; results/exp09_window_summary.csv; 20 windows/model, ctx 8192, window 4096, bootstrap 95% CI)
Four conditions per window: full cache over 8192 tokens; RotatingKVCache(max=4096, keep=4) over the same 8192; full cache over only the LAST 4096 tokens ("trunc"); full cache over (first 4)+(last 4092) ("sink").
dNLL vs the full cache:
  Llama-3.2-1B : window +1.777 [1.550, 2.013] | trunc +0.004 | sink +0.002  -> window-minus-trunc +1.773 [1.548, 2.015]
  Qwen3-0.6B   : window +0.542 [0.398, 0.687] | trunc +0.029 | sink +0.030  -> +0.513 [0.375, 0.649]
  Qwen3-1.7B   : window +0.214 [0.109, 0.324] | trunc +0.073 | sink +0.067  -> +0.141 [0.008, 0.269]
  Qwen3-4B     : window +0.024 [-0.059, 0.100]| trunc +0.026 | sink +0.026  -> -0.002 [-0.084, 0.072]  (NO artifact)
Readings: (1) discarding half the context costs almost nothing on these prompts (trunc <= +0.07 NLL), so the window penalty is not lost information;
(2) the rotating-cache implementation costs up to +1.77 NLL on three of four models and nothing on the largest; (3) keeping 4 sink tokens adds nothing at this length (trunc ~ sink).
Consequence: windowed-cache baselines measured in this runtime report an implementation artifact of unknown origin (we did not isolate it; the obvious suspect is position handling after rotation),
and that artifact is model-dependent, so any such baseline must be validated per model. This also explains the near-constant penalty across window sizes noted in F23.

## F39  THE FAILURE LAW IS WIRED MEMORY, NOT demand/capacity: three panics, three unrelated workloads, one threshold (results/known_failures.json)
  panic 1 (2026-10-05): 4 models, 16K ctx, 16-bit KV, 7.0 GiB wired ballast  -> wired 14.89 GiB, watchdog timeout 91 s
  panic 2 (2026-10-05): 4 models, 16K ctx, 8-bit KV chunk 2048, 5.0 GiB ballast -> wired 14.89 GiB, watchdog timeout 91 s
  panic 3 (2026-10-06): 1 model (Qwen3-0.6B), 32K ctx, 16-bit KV, 6.3 GiB ballast -> wired 14.88 GiB, watchdog timeout 93 s
All three on a 16 GiB machine: the panic occurs at 14.88-14.89 GiB wired (93.0-93.1% of RAM) regardless of model count (1 vs 4), context (16K vs 32K), KV precision or ballast level, and always as
`watchdog timeout: no checkins from watchdogd in 91-93 seconds`. Mechanism (consistent with the reports, not instrumented): wired pages cannot be reclaimed, so past ~93% the kernel cannot satisfy essential
daemons, watchdogd stops checking in, and the kernel panics after its ~90 s grace period.
This CORRECTS the demand/capacity (rho) framing used in F8/F33 and in the draft: panic 3 had predicted rho 0.84, comfortably inside the "survived" envelope, because analytic demand does not count the wired ballast.
rho is a poor predictor of this failure; wired memory is a good one, and it is the signal the pa_wired variant (F20) was built on. The three points are consistent with a usable safety ceiling near 14.0 GiB wired
(the highest level observed without a panic in the logged runs was 14.81 GiB, F7).

## F40  My safety sampler fails under exactly the condition it guards (results/exp11.log)
The monitoring thread died with `subprocess.TimeoutExpired: Command '['sysctl', '-n', 'kern.memorystatus_vm_pressure_level']' timed out after 5 seconds`: under extreme wired-memory pressure even `sysctl` stalls,
so the thread that enforces the swap cap, the critical-pressure abort and the available-memory floor was NOT running during the dangerous period. A watchdog that is itself starved of memory cannot protect a run.
Methodological lesson for anyone replicating: the guard must survive the failure mode (no subprocess calls in the hot path, pre-opened handles, and a gate on PREDICTED wired memory before the cell starts rather than
reaction during it).

## F41  Shielding QUANTIFIED across every existing hardware request -- the configuration-generalisation the crashed sweep was meant to provide (analysis/pooled_shielding.py; results/pooled_shielding.csv)
Data: 11,953 completed 16-bit full-cache requests in 247 cells from 16 runs (ballast 0-7 GiB, prompts 2K-16K, many loads/policies/residency budgets, with and without foreground load). Pressure covered:
OS level >= 2 for 19.8% of requests, level 4 for 0.7%; swap-out up to 113,591 pages/s; available RAM down to 0.44 GiB; wired up to 14.81 GiB. No new hardware runs.
Outcome: decode ratio = measured ms/token / isolated ms/token for the same model and context (calibration). Cell-clustered bootstrap (requests within a cell are not independent).
- Power check: GPU sharing is detected strongly, log1p(concurrency) coefficient +1.185 [1.163, 1.209], i.e. about x2.3 for one concurrent request. The model can see effects.
- Solo decodes (concurrency < 0.1; no GPU sharing; 3,599 requests, 247 cells): median ratio 0.973 with no swap-out vs 0.999 above 5,000 pages/s (+2.7%); 0.972 at OS pressure level 1 vs 0.985 at level 2 and 1.013 at level 4 (n=17).
- Within-experiment fixed effects (13 run families with pressure variation): warn-level pressure +2.0% [1.3%, 2.9%]; critical adds nothing detectable (-0.1% [-2.4%, +2.3%]); swap-out +0.06% per 1,000 pages/s.
  Per family, level>=2 vs level 1: -2.3% ... +4.1%, never more than 4.1%.
  CORRECTION (2026-10-06): the within-family numbers above were first computed ad hoc. They are now produced by analysis/pooled_shielding.py
  (results/pooled_shielding_summary.json): on SOLO decodes with family fixed effects, 13 families: warn +2.03% [+1.35%, +2.91%], critical -0.15% [-2.37%, +2.35%],
  swap-out +0.06% per 1,000 pages/s (reproduced). The per-family range was NOT reproduced: with at least 20 solo decodes under each condition (7 families)
  it is +0.6% ... +4.6%; the paper uses the script's numbers. Secondary model over ALL requests (concurrency also modelled, family fixed effects):
  warn -3.0% [-4.6%, -1.5%], critical -9.0%, swap-out +0.25% per 1,000 pages/s -- no positive pressure effect, i.e. no slowdown under that model either.
- Prefill is more sensitive than decode: +5% at warn pressure and about +1% per 1,000 pages/s swap-out in the pooled model (so roughly +10% at 10k/s), consistent with the one TTFT rise seen at ballast 6 GiB / 16K (F7).
CORRECTION to the wording "flat" used in F7 and the draft: decode is NEARLY insensitive (about 2%, two orders of magnitude below GPU sharing), not literally flat; prefill shows a modest, larger sensitivity at extreme swap.
Caveats: observational (pressure was not randomised within cells); the foreground-load flag is confounded with experiment type and is not interpreted; one machine.

## F42  Who wires the stack's memory? Memory is wired only WHILE a model executes, whatever the runtime's wired limit (exp12, Amendment 14; results/exp12_wired_accounting.csv)
One model per fresh process, no ballast, 8,192-token prompt + 32 tokens, 3 reps per (model, condition), random order. System wired memory (vm_stat) relative to the pre-launch baseline:
- After loading (weights in memory, idle): +0.00 GiB (|delta| <= 0.01) in every run. Idle weights are NOT wired.
- During generation: Qwen3-0.6B +2.35..+2.36 GiB in all three conditions (MLX peak 1.78 GiB); Qwen3-4B +4.61..+4.68 (default), +3.74..+3.96 (mlx-lm wired-limit call disabled),
  +4.01..+4.43 (limit set to 1 GiB) vs MLX peak 3.73 GiB. The wired increase is always >= the runtime's own peak allocation (ratio 1.00-1.33).
- 5 s after generation, and after process exit: back to +0.00 GiB (|delta| <= 0.01).
- Latency, default vs limit disabled: TTFT +0.7..+1.2%, decode +1.6..+1.7% (no memory pressure).
Pre-registered predictions: P1 PASS (default >= 80% of MLX peak); P2 FAIL (with the limit disabled the wired increase is still >= 100% of MLX peak); P3 FAIL (a 1 GiB cap does not
cap it: 4.0-4.4 GiB); P4 PASS (< 5% latency difference).
Interpretation: the wiring is a property of executing GPU work on this platform (buffers referenced by running GPU work are wired by the system), not of mlx-lm's
`set_wired_limit` call, which adds at most about 0.7-0.9 GiB (Qwen3-4B) and cannot cap it. Consequences: (1) the shielding mechanism of F9/F41 is measured, not inferred, during
execution; (2) idle models are NOT wired, so their weights are reclaimable between requests -- consistent with prefill (which starts from idle weights) being more pressure-sensitive
than decode (F41); (3) total wired memory = ballast/other wired + the full footprint of every model executing at that moment, and no user-level knob in this runtime caps it, which
is how concurrent long-context requests plus ballast reached the 14.88-14.89 GiB panic level; (4) the runtime's own peak-memory counter UNDERSTATES the wired footprint by
0.02-0.95 GiB, so a wired-memory gate must budget more than the runtime reports (the released gate's 1 GiB margin covers the observed excess).
Caveats: one machine; two models; one context; the system attribution of wired pages to GPU execution is inferred from timing (wired rises exactly during generation and falls
after), not from kernel instrumentation.

## F43  Second runtime (llama.cpp 0.6.0, Metal): the 8-bit-KV peak penalty belongs to NON-FUSED attention, and wiring policy differs by runtime (exp13, Amendment 15; results/exp13_summary.json)
Qwen3-0.6B (official GGUF Q8_0), 8,192-token prompt, 8,448 KV cells, buffer sizes as reported by llama.cpp itself:
- Fused (flash) attention: q8_0 KV buffer 924 -> 491 MiB (-46.9%); GPU memory above weights -44.2% (chunk 512) and -42.2% (chunk 2048); no transient. TTFT x1.10 / x1.05,
  decode x0.77 (23% faster). Q1 PASS.
- Non-fused attention: llama.cpp REFUSES a quantized V cache ("quantized V cache requires flash_attn to be enabled"); the 16-bit compute buffer grows from 303 MiB (chunk 512) to
  1,210 MiB (chunk 2048) = 4.58 bytes per added score element, the same scaling and almost the same constant as MLX's quantized path (fitted 4.12, F35). Q2 PASS.
- Wiring: the wired increase while IDLE is 92-101% of llama.cpp's GPU (Metal) buffers and stays until the process exits (MLX: wired only while executing, F42). Q3 PASS; the
  unpredicted Q4 outcome: llama.cpp keeps its memory wired permanently.
Interpretation: the MLX peak penalty is an implementation property of attending over a quantized cache without a fused kernel, not a property of 8-bit KV; a fused runtime gets
the textbook saving. For multi-model stacks the runtime's wiring policy matters: an idle llama.cpp model holds wired memory (weights + KV preallocated for the full context +
compute buffers) for as long as it is loaded, while an idle MLX model holds none.
Caveats: weights differ from the MLX runs (GGUF), one runtime version, two requests per configuration, one prompt length.

## F44  Post-hoc strengthening of existing results (Amendment 14 log; no new hardware runs)
- MMLU non-inferiority of 8-bit KV (exact conditional paired interval, margin -0.02 chosen after seeing the data): non-inferior on 4/4 models at chunk 2048 (lowest one-sided 95%
  bound -0.017) and at chunk 256 (-0.018); 4-bit KV non-inferior on 0/4 (results/kv_noninferiority.csv).
- Pooled shielding robustness: the solo within-family warning effect is +2.09/+2.03/+2.20% for solo thresholds 0.05/0.1/0.25 concurrent requests (+3.35% at 0.5, where some GPU
  sharing enters) and +1.51..+2.48% leaving out any one family (results/pooled_shielding_summary.json).
- Summary figure (paper Fig. 1): all 247 cells, solo decode ratio vs peak wired memory in the cell: within a few percent from 6 to 14.81 GiB wired; panics at 14.88-14.89.
F43 addendum (Llama-3.2-1B-Instruct, GGUF Q4_K_M, Amendment 15b): KV 264 -> 140 MiB (-46.9%); GPU memory above weights -36.8% (chunk 512) and -22.4% (chunk 2048)
with fused attention (the compute buffer, 72 / 289 MiB, does not depend on KV precision; Llama's KV is small, so the relative saving is smaller); TTFT x1.03 / x1.01,
decode x1.07 / x0.95; non-fused compute buffer 563 -> 2,250 MiB = 4.26 bytes per added score element; quantized V cache refused without fused attention; idle wired
96-100% of GPU buffers. Contrast: in MLX at chunk 2048 the same model's 8-bit peak above weights is 3.3x its 16-bit peak (exp06). Both llama.cpp predictions Q1-Q3 hold
for both models. Qwen3-4B was not run (Amendment 15b).


## F45  Root cause of the rotating-window artifact: the sink slots are masked during chunked prefill (exp09b, Amendment 16; results/exp09b_summary.csv)
mlx-lm 0.32.0 RotatingKVCache.make_mask (N > 1) = create_causal_mask(N, offset=min(max_size-1, offset), window_size=max_size): a sliding window over the
concatenated key array whose first `keep` entries are the attention sinks once the cache is full, so almost every prefill query cannot see them. Fix tested:
keep the first `keep` mask columns True (one line). Same 20 windows per model as exp09; the stock cache reproduces exp09 exactly (max |diff| 0.0000).
Excess NLL over the sink control, stock -> fixed [95% CI]: Qwen3-0.6B +0.512 -> +0.011 [-0.005, +0.030] (98% removed); Llama-3.2-1B +1.775 -> +0.320
[+0.206, +0.440] (82% removed, residual unexplained); Qwen3-1.7B +0.147 -> -0.080 [-0.111, -0.048] (fixed window within 0.013 of the FULL cache: its cached
K/V were computed while evicted context was still visible, so it beats a control that re-encodes the retained tokens from scratch); Qwen3-4B -0.002 -> -0.020.
Predictions: R1 PASS; R2 FAIL on Llama-3.2-1B (residual) and on Qwen3-1.7B (favorable direction); R3 PASS. Wording fix: the controls retain the same TOKENS,
not the same information. A bug report draft for the mlx-lm maintainers is in docs/mlx_lm_rotating_cache_issue.md (not submitted).

## F46  Safety gate validated retrospectively; highest survived wired level is 14.85 GiB (analysis/gate_validation.py; results/gate_validation.csv)
32 single-target cells: the gate's peak model (without its 1 GiB margin) over-predicts peak wired memory by a median of +0.20 GiB (range -0.44 to +1.73),
never under-predicting by more than 0.44 GiB. At the 13 GiB ceiling it admits every cell whose observed peak was below 11.54 GiB and refuses 20 cells that ran
without a panic (11.54-14.85 GiB). It refuses all three panic configurations, but the 1-model 32K one only through FIT_CTX_MAX: the peak model would have
under-predicted it by 5.86 GiB (extrapolation beyond the fitted 16K). CORRECTION: the highest wired level logged without a panic is 14.85 GiB (exp01_esc_b7,
b7_c16384 -- the same configuration as the first panic -- aborted by the swap cap 9 s after that peak); 14.81 GiB is the highest in a completed cell.
The paper previously said 14.81 for both.

## F47  The remaining Llama-3.2-1B window penalty is sliding-window attention itself, not a runtime defect (exp09c, exp09d; Amendments 17, 17b)
- Gap control (full cache over the 4 + 4092 retained tokens at their ORIGINAL positions): excess over the sink control +0.018 [+0.011, +0.025] on Llama-3.2-1B and
  +0.023 / +0.003 / -0.002 on the Qwen3 models -> positions explain almost nothing. G1 FAIL (we predicted the residual was positional), G2 PASS.
- One-token prefill of the rotating cache (single-token path only; Llama-3.2-1B, windows 0/4/8/12/16 fixed in advance): equals the sink-fixed window to within
  0.0012 NLL on all five windows; one-token minus gap +0.147 = fixed minus gap on the same windows. H1 FAIL (residual persists) -> no defect remains in the
  multi-token path after the fix; the residual is how this model behaves under sliding-window attention (the KV of retained tokens computed with sliding
  context), the same mechanism that HELPS Qwen3-1.7B (-0.078 vs gap).
Net: the rotating-window "artifact" = a runtime masking bug (removed by the fix) + a model-dependent effect of the technique itself.
