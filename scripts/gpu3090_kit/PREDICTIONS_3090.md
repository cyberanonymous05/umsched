# Predictions for the RTX 3090 runs (written 2026-11-27, before any of these runs)

Planned as PREREGISTRATION Amendment 54 (Amendment 53 is the second Apple device, M2). This file is fixed before the runs.
Do not edit it on the GPU machine. `run_all.sh` checks its SHA-256 against `SHA256SUMS` and refuses to start if it changed.

Platform: Linux x86_64, NVIDIA GeForce RTX 3090 Ti (24 GiB GDDR6X, discrete GPU; the same GA102 Ampere chip and CUDA compute capability 8.6
as the RTX 3090, with more SMs, higher clocks and higher memory bandwidth). The exact GPU name and driver are recorded from nvidia-smi in
out/env_machine.txt. No prediction below involves speed, so the Ti's higher clocks do not enter any test. This is NOT an Apple device and NOT unified memory. Nothing here can test
shielding, wired memory, the 14.88 GiB failure level, memory pressure, or the scheduling policies. The paper must never call this machine a
second Apple device.

## T1. Do the KV-precision findings hold on other model families? (PyTorch, bf16 weights, same protocol as Amendments 21 and 24)

Reviewer concerns: R1 #3 (one quantizer, applicability), R1 #7 (other model architectures), R7 (broader validation, ablations),
R4 and R5 (novelty, "beyond the specific runtime").

Code: `experiments/second_impl_kv_quality.py` and `experiments/second_impl_kv_variants.py`, unchanged from Amendments 21/24
(same quantizer, group 64, post-RoPE, same 2K/8K WikiText windows, 20 windows per context, 64 scored tokens, same 300 MMLU questions,
same 40 passkey prompts at 8K, same key-channel diagnostic).

New models (all ungated, all with a trained context of at least 32K tokens, head_dim divisible by 64):
Qwen/Qwen3-8B, Qwen/Qwen2.5-1.5B-Instruct, microsoft/Phi-4-mini-instruct, ibm-granite/granite-3.3-2b-instruct, HuggingFaceTB/SmolLM3-3B.
The four earlier models (Qwen3-0.6B, Llama-3.2-1B-Instruct, Qwen3-1.7B, Qwen3-4B) are not rerun; their Amendment 21/24 results are used for G2.

Definitions: dNLL = mean over 20 windows of (NLL with the variant minus NLL with the 16-bit cache). "base4" = uniform 4-bit K and V.
"ratio" = mean key-channel max/median ratio from the diag task (Amendment 24; earlier values 2.9 Llama-3.2-1B, 7.4 Qwen3-4B,
13.9 Qwen3-1.7B, 15.1 Qwen3-0.6B).

- G1 (8-bit is neutral). On every new model: |dNLL(8-bit)| <= 0.05 at 2K and at 8K; MMLU accuracy(8-bit) - accuracy(16-bit) >= -0.02;
  passkey accuracy(8-bit) >= accuracy(16-bit) - 0.05.
- G2 (the key-outlier ratio predicts 4-bit damage). Over all nine models: Spearman correlation between ratio and base4 dNLL >= 0.6 at 2K
  and at 8K. Every model with ratio < 5 has base4 dNLL < 0.3 at 2K. Every model with ratio > 10 has base4 dNLL > 1.0 at 2K.
- G3 (keys carry the damage). For every (new model, context) with base4 dNLL > 0.3: 8-bit keys with 4-bit values (k8v4) remove at least
  80% of the base4 dNLL, and 4-bit keys with 8-bit values (k4v8) remove at most 30%.
- G4 (per-channel keys fix it). On every new model, per-channel 4-bit keys (kchan) give dNLL <= 0.15 at 2K and at 8K.
- G5 (attention sinks are not the cause). For every (new model, context) with base4 dNLL > 0.3, keeping the first 4 tokens in full
  precision (sink16) removes at most 20% of the base4 dNLL.
- G6 (Qwen3-8B). Qwen3-8B has ratio < 7.4 and base4 dNLL < 0.5 at 2K and at 8K (a moderate loss, in line with the moderate uniform
  4-bit losses reported for Qwen3-8B by RateQuant, arXiv:2605.06675).

## T2. Peak memory on a second backend: does the chunk transient appear, and can the predictor be recalibrated? (MLX 0.32.3 CUDA, 16-bit KV)

Reviewer concerns: R1 #7 (predictor on other hardware; is recalibration needed), R4 #4 (predictor reliability), R7 (more platforms),
R5 (beyond this runtime), R1 #1 (which findings are software and which are device).

Code: `kit_tasks/peaks_mlx.py`, the measurement loop of `experiments/exp08_kv8_prefill.py` (reset peak, stream_generate 48 tokens, EOS banned,
peak above weights = mx.get_peak_memory - active memory after load). Four MLX 4-bit models (the paper's stack), contexts
1024, 2048, 4096, 8192, 12288, 16384 tokens, prefill chunks 2048, 1024, 512, 256, two repetitions. 16-bit KV only (the pinned
MLX CUDA backend has no quantized_matmul for the batched prefill shapes, Amendment 20). A smoke test in Amendment 20 found 16-bit peaks of
1.71 / 1.30 / 1.23 GiB at chunks 2048 / 512 / 256, so this backend's 16-bit attention appears not to be chunk-insensitive as on Metal.

- C1. At 8,192 tokens, peak above weights at chunk 2048 exceeds that at chunk 256 by >= 0.2 GiB on every model.
- C2. The extra peak over chunk 256, at contexts 4096-16384 and chunks 512-2048, fits beta x n_heads x (chunk - 256) x context
  (one free parameter beta, the same model as Sec. V-C; n_heads = query heads) with R^2 >= 0.9. beta is reported, not predicted.
- C3. At chunk 2048, the per-model slope of peak against tokens (contexts 2048-16384) exceeds the analytic 16-bit KV bytes per token by
  at least 25% on every model (the transient grows with context).
- C4. A per-model linear predictor refitted on three contexts (2048, 8192, 16384; chunk 2048) predicts the held-out contexts 4096 and
  12288 with median absolute error <= 0.10 GiB, while the Mac-calibrated analytic baseline (the frozen controller's weights + workspace +
  KV bytes) applied unchanged has median absolute error >= 0.30 GiB on the same points.

## T3. Newest MLX on CUDA (exploratory, no predictions)

Install the newest mlx / mlx-lm available on the day and repeat T2 at 4096 and 8192 tokens with 16-bit AND 8-bit KV. Record whether 8-bit
KV prefill now runs on CUDA. If it runs: report the 8-bit vs 16-bit peak at each chunk and whether a 256-token chunk brings the 8-bit peak
below 16-bit (on the M5: 21-34% below). Exploratory, because the version differs from the paper's pinned stack.

## T4. Is the sink-mask bug still in the newest mlx-lm? (exploratory, no predictions)

Reviewer concern: R5 ("unclear whether these findings apply beyond the specific runtime version"). Run
`experiments/exp09_window_anomaly.py` unchanged with the newest mlx-lm (window 4096, context 8192, 20 windows, four models) and report the
stock-window excess (window minus sink NLL) next to the pinned-version values (Amendment 20, results/prev_second_platform/window_replication.json).

## Rules for all tasks

One GPU job at a time. No sudo, no driver, power-limit or clock changes. A GPU temperature guard stops a task if the GPU reaches 88 C in
three polls in a row; a tripped guard stays stopped and is reported, not retried. Every failure is reported as a failure. A prediction that
fails is reported as failed, not rescued by a changed analysis.
