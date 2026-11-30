# Mac re-check of gpu3090_results_20261127_1933.zip (2026-11-28)

Zip sha256 0bc26f318a885d4d80cf7669eb37726aa08e856490ea2c59ddd999a5990c1ea5 (90 files). Extracted only in a sandbox dir; Python run with -I.

## Integrity
- Platform: NVIDIA GeForce RTX 3090 Ti, driver 580.178.04, 24564 MiB, Linux 6.8 x86_64 (container), Python 3.11.13.
- GPU machine used the ORIGINAL kit: PREDICTIONS_3090.md sha256 23c22d916b955d7cfdb3030f8309e0f2bfbf22e62e00b849fb9a9bc48ca3286a
  (the hash written before any run). Only difference from the Mac copy (906982...): the platform line (3090 vs 3090 Ti).
  The other 34 hash-checked files are identical to the Mac kit.
- No GUARD_TRIPPED. Max GPU temperature 81 C (guard at 88 C).
- summary.json recomputed on the Mac with the Mac kit's summarize_3090.py (run_summary.py here): 0 differences.
- All T1 files complete (MMLU 300x3, NLL 40x3, passkey 40x3, variants 40x4 per model), no NaN.

## Deviations recorded on the GPU machine (out/DEVIATIONS.md)
1. Platform is 3090 Ti (protocol unchanged).
2. T4: sysmon.py import guard for macOS libSystem (environment-only; T4 does not use the guarded function).
3. T2 first attempt: 18/192 configs crashed ("Cache thrashing ... MLX_CUDA_SDPA_CACHE_SIZE", reasoner 8K chunk 256 onward).
   Rerun by the authors' decision with MLX_CUDA_SDPA_CACHE_SIZE=1024: 192/192. 168/174 overlapping configs identical,
   max diff 0.078 GiB. First attempt predictions: C1 FAIL (missing data), C2 FAIL, C3 FAIL, C4 PASS.
4. T3b (exploratory, user request on GPU machine): 8-bit KV on CUDA via a non-stock shim (contiguous K/V + folded GQA heads).

## Results (rerun T2)
- G1 PASS, G2 FAIL (Spearman 2K 0.633, 8K 0.533 < 0.6; threshold subconditions hold), G3 PASS, G4 PASS, G5 PASS, G6 PASS.
- C1 PASS, C2 FAIL (R^2 -0.14), C3 FAIL (slope/KV ratios 0.56, 1.03, 1.25-, 1.11; router 1.2458 just below 1.25), C4 PASS (0.049 vs 0.503 GiB).
- G2 failure driver: Qwen2.5-1.5B-Instruct, mean ratio 6.6, base4 dNLL +6.54 (2K) / +7.99 (8K). Without Phi-4 at 8K, Spearman 8K = 0.48 (still fails).

## Problem found on the Mac: Phi-4-mini-instruct at 8K is INVALID
- 16-bit NLL 2.17 at 2K but 9.93 at 8K; passkey 0/40 at 16/8/4-bit, output "and and and ...".
- Cause: transformers 5.21 LongRoPE picks short or long RoPE factors per forward call from max(position_ids)+1 > 4096.
  With 2048-token chunked prefill, the first 4096 cached keys get short factors and later chunks long factors.
- Mechanism check (longrope_chunk_test.py, tiny random Phi-4-shaped model, CPU, 8192 tokens): max|chunked - full| = 0.051;
  with long factors forced for the whole window = 0.0 (exact).
- Phi-4 2K NLL, 2K variants and MMLU are unaffected (all positions < 4096). No other model uses LongRoPE.

# Addon A re-check (gpu3090_addonA_results_20261127_2042.zip, sha256 80bf015fa93881ad9afba1435c8bd5653c18073c435399e72969d91b051bdb05)

- SHA256SUMS and PREDICTIONS_PHI8K.md (64b600f3...) identical to the Mac copies. No GUARD_TRIPPED, max GPU temp 80 C, no DEVIATIONS file.
- transformers 5.21.1. Fix applied to 61 (quality) and 81 (variants) long-context calls, 60/80 short calls untouched (as designed).
- Mac recompute of summary_addon.json: 0 differences.
- P0 PASS: all 140 2K values bit-identical to the first run (max diff 0.0).
- P1 PASS: 16-bit NLL 8K 2.001 (first run 9.927; 2K 2.168); passkey 40/40 at 16/8/4-bit.
- P2 PASS: dNLL(8-bit) 8K -0.0009; passkey 8-bit 40/40.
- P3 PASS: kchan 8K +0.005. base4 8K +0.050 (<0.3, so G3/G5 not applicable). k8v4 +0.006, k4v8 +0.051, sink16 +0.058. All variants passkey 40/40.
- G2 recomputed with corrected Phi-4 8K: Spearman 8K 0.500 (first run 0.533); G2 stays FAIL.
- Machine identity: RTX 3090 Ti GPU-4e013f6b-e7da-744a-e20d-117c1cdb41dd, VBIOS 94.02.A0.00.01, AMD Ryzen 9 9900X, 12 CPUs, 62 GB RAM,
  no /root/umsched_second_platform. Amendment 20 recorded 40 CPU cores and 152 GB RAM, so this is a DIFFERENT machine from
  Amendments 20/21/24: those keep "RTX 3090"; Amendment 54 is "RTX 3090 Ti".
