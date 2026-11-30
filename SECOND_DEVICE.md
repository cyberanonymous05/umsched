# Replicating on a second Mac (the single biggest upgrade to the evidence)

> **Update 2026-11-28: done.** A friend's M2 (8 GB, macOS 15.6.1) ran the safe kit (`second_device_safe/`) on 2026-11-27; results in
> `results/second_device_m2/`, written up as Amendment 53 (7 of 8 predictions held; Z7 per-window bound failed in one window; the optional
> pressure step Z8 ran on 2026-11-28 and held, but the OS pressure level stayed normal, so shielding and the failure level are still untested on a second Mac). Paper: Sec. "A Second Apple-Silicon Mac", Supplement S5.


Why: every result comes from ONE 16 GiB M5. A second machine -- another chip generation and, ideally, a different RAM size -- tests whether
(a) the stack stays shielded (decode within a few percent under pressure), (b) memory is wired only while a model executes, and (c) MLX's
8-bit-KV peak penalty appears there too.

## Option A: rent a cloud Mac for a day (no risk to your own machine)
Apple's macOS license requires a 24-hour minimum, so providers bill a day at a time. Prices listed on the providers' pages when this was written (check before buying):
- Scaleway Apple silicon: Mac mini M2 16 GB about EUR 0.17/h, M4 16 GB about EUR 0.22/h (24 h minimum, so about EUR 4-6 in total).
- AWS EC2 Mac (dedicated host, 24 h minimum): M1 instances were about USD 0.65/h; newer types cost more.
Steps: create the instance with your SSH public key, `ssh` in, copy this repository (without `models/` and `results/raw/`), run
`scripts/second_device_kit.sh`, and copy `results/device_bundle_<hostname>.tar.gz` back. On a rented machine a kernel panic only costs a reboot; still, the kit never schedules a
cell above the wired-memory ceiling.

## Option B: a friend's or lab Mac
Same kit. SAVE ALL WORK first and quit heavy apps: step 6 pushes the machine into heavy swapping.

## What the kit does (`scripts/second_device_kit.sh`, about 60-120 min)
1. installs the pinned environment and downloads the four 4-bit models (about 4.3 GB) and WikiText;
2. records device facts and runs `scripts/preflight.sh`;
3. calibrates the device (`experiments/exp00_calibrate.py`);
4. wired-memory accounting (`experiments/exp12_wired_accounting.py`; one model, no ballast) -- mechanism;
5. 8-bit versus 16-bit KV peak memory (`experiments/exp06_kv_memory.py`; one model, no ballast);
6. single-target sweep with all four models resident at ballast 0, 1/8, 1/4, 5/16 and 3/8 of RAM and 2K/8K prompts; EVERY cell first passes
   `umsched/safety.py` (predicted wired memory <= 13/16 of RAM), and refused cells are logged, not run;
and packs everything into `results/device_bundle_<hostname>.tar.gz`. Analysis on this side: `analysis/pooled_shielding.py` (shielding),
the exp12 summary in `analysis/paper_numbers.py`, and `analysis/plot_gate1.py`.

## Safe mode for a personal or borrowed Mac: `scripts/second_device_kit.sh --safe-only` (added 2026-10-29)
Runs steps 1-5 plus 5b (8-bit KV with a smaller prefill chunk, `exp08`) and 5c (rotating-window root cause, `exp09b`), each with ONE model at a time and NO ballast, and skips step 6, the only step that
stresses memory. A kernel panic needs wired memory near 93% of RAM; none of these steps comes close (the study machine peaked at 2.4-4.7 GiB above idle per model in `exp12`).
What it can replicate on another machine: (a) memory is wired only while a model executes (Sec. IV-C), (b) the 8-bit-KV peak penalty and the chunk-size lever (Sec. V), (c) the sink-mask bug and its fix (Sec. V-E).
What it cannot: the shielding sweep and the wired-memory failure level (14.88 GiB of 16), which need ballast; run the full kit on a rented Mac for those. Steps 5b and 5c are new and were NOT tested on a Mac before this release;
they continue on failure and are marked optional. Report whatever comes out, including disagreement: SiliconBench (arXiv:2609.19169) reports page compression of active KV pages on a 32 GB M1 Pro, so a different result on
another chip would be informative, not embarrassing.

## What was done without a second Mac (2026-10-29, Amendment 20): `scripts/second_platform_linux.sh`
A Linux/NVIDIA machine cannot replace a second Mac. It was used for the one claim that needs only 16-bit caches and is a property of the mlx-lm release: the rotating-window artifact. It replicated (window NLL within 0.020 of the Mac, fix removes 97% / 82%, one-token prefill within 0.002;
results/second_platform/). Setup notes learned the hard way: MLX's CUDA backend JIT-compiles kernels and needs CUDA headers (assemble a CUDA_HOME from the `nvidia-cuda-runtime-cu12` and `nvidia-cuda-cccl-cu12` pip packages if no toolkit is installed); run one GPU job at a time
(three concurrent jobs exhausted 24 GiB); `MLX_CUDA_GRAPH_CACHE_SIZE=20000` for one-token prefill; set `mx.set_default_device(mx.cpu)` BEFORE importing mlx_lm if you want the CPU (mlx_lm creates its generation stream at import), though the CPU path is far too slow here.
Not testable there: quantized KV (no quantized_matmul for the batched shapes), unified memory, wired memory, shielding. The Mac-only items in this file remain the biggest open upgrade.

## Where the datasets go (they are NOT in the zip)
`results/data/azure/AzureLLMInferenceTrace_{conv,code}.csv` (github.com/Azure/AzurePublicDataset, data/), `results/data/wikitext103_test.txt` (built by scripts/second_device_kit.sh from Salesforce/wikitext), `results/data/mmlu/{test,dev}.parquet` (cais/mmlu, config "all").
The PyTorch experiments read them from there by default; override with UMSCHED_CORPUS and UMSCHED_MMLU. The 300 MMLU questions are `test.sample(300, random_state=0)`; their gold answers match the Mac run (checked), which verifies you have the same parquet.

