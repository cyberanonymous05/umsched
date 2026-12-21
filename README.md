# umsched -- memory behavior of concurrent small-language-model inference on a 16 GB unified-memory Mac

Code and data for the manuscript *Memory Behavior of Concurrent Small-Language-Model Inference on a 16 GB Unified-Memory
Apple-Silicon Device* (submitted to IEEE Access). Archived on Zenodo, all versions:
[doi:10.5281/zenodo.24696882](https://doi.org/10.5281/zenodo.24696882); v1.0.0 is [doi:10.5281/zenodo.24696883](https://doi.org/10.5281/zenodo.24696883), and v1.1.0, [doi:10.5281/zenodo.25505886](https://doi.org/10.5281/zenodo.25505886),
matches the third version of the manuscript. Contents: the measurement harness, every
experiment script and its configuration, the analysis scripts, the replication kits for a second Mac and for NVIDIA
GPUs, the processed results and the raw per-request measurements and host telemetry.

**Where to start**
- `CLAIMS.md` -- the claims register: every quantitative claim of the paper with the result file and the script that
  produce it, and its evidence grade.
- `PREREGISTRATION.md` -- the protocol and its dated amendments (numbered to 57; 23 is unused), each written before the
  data it governs, with its predictions and outcome, including failed predictions and errors found in our own protocol.
  Each amendment names its experiment script, configuration and result files.
- `LIMITATIONS.md` -- what the evidence does not show. `POSTHOC_REGISTER.md` -- every analysis not fixed in advance.
- `results/MANIFEST.json` -- SHA-256 of the files under `results/`, `umsched/`, `experiments/`, `analysis/`, `scripts/`
  and `tests/` (text logs excluded), with the runtime and OS build.

## What was found (summary; the paper and `CLAIMS.md` are authoritative)
One device: Apple M5, 16 GB unified memory; four 4-bit models (0.6-4B parameters) on MLX 0.32.3 / mlx-lm 0.32.0.
- **Shielded decoding.** Across 11,953 requests in 247 configurations, memory pressure from wired ballast slowed median
  decoding by about 2% (observational) and the 95th percentile by 7%, whereas one concurrent request slowed it 2.3-fold,
  because a model's memory is wired while it executes. Idle models whose memory was swapped out answered their first
  request 7-12 times slower.
- **Abrupt failure.** Three induced kernel panics occurred at 14.88-14.89 GiB wired memory on this machine.
- **8-bit KV cache** keeps quality within a pre-registered bound but raises peak memory at the default prefill chunk,
  because quantized attention materializes its score matrix; with a 256-token chunk, single-model peak system wired memory
  was 12-30% below a 16-bit cache (21-34% above the weights in MLX's counter) at 60-177% longer time to first token. A second Mac (M2, 8 GB) reproduced these peaks within 0.007 GiB.
- **4-bit KV cache.** Uniform 4-bit quantization collapses three of nine models through their keys, which a key-outlier
  ratio does not predict; per-channel keys avoid it.
- **Windowed caches.** The penalty of the stock rotating-window cache is mostly a masking bug, reproduced on NVIDIA hardware.
- **Predictor.** A measured-footprint predictor cuts in-range peak-memory error 5.6-fold, but under concurrency system
  wired memory exceeded the summed admission estimate plus a 1 GiB margin in 0.9% of samples, mostly within a second
  after a request ended, so admission needs a guard on measured wired memory.
- **Scheduling.** In a pre-registered comparison at 4 GiB of wired ballast, admission control, a concurrency cap and
  eviction each lowered time-to-first-token attainment; a controller with two known defects corrected, rerun with its
  unmanaged baseline on one OS build (Amendment 57), also lowered it.

## Layout
- `umsched/` -- harness: telemetry (`sysmon`), wired `ballast`, workers, `runner`, `workload`, `policies`, `sim`,
  `safety` (wired-memory pre-flight gate), `socpower` and `membw` (IOReport GPU energy, performance states, memory bandwidth)
- `experiments/` -- characterization, policy, KV-cache, long-run, low-power and thermal experiments (`exp00`-`exp29`)
- `analysis/` -- statistics and summaries (`stats.py`, `pooled_shielding.py`, `kv_noninferiority.py`, `exp*_summary.py`, ...)
- `scripts/` -- run pipelines (`pipeline_*.sh`), the wired-memory guard (`guarded_run.py`), model download, the second-Mac
  kit (`second_device_kit.sh`), the earlier PyTorch/CUDA run (`second_platform_linux.sh`) and the NVIDIA kits
  (`gpu3090_kit/`, `gpu3090_addon_phi8k/`; code, predictions written before the runs, run scripts)
- `results/` -- processed results (CSV/JSON) and logs; `results/raw/` per-request logs and host telemetry;
  `results/second_device_m2/` the second-Mac bundles as returned; `results/second_platform/` and `results/gpu3090ti/`
  the NVIDIA results
- `tests/` -- unit tests of the harness and the statistics
- `RUNBOOK.md`, `SECOND_DEVICE.md` -- how the runs were made and how to repeat them on another Mac

## Reproduce
```bash
uv venv --python 3.11 .venv && uv pip install --python .venv/bin/python -r requirements.lock
for m in Qwen3-0.6B-4bit Llama-3.2-1B-Instruct-4bit Qwen3-1.7B-4bit Qwen3-4B-4bit; do ./scripts/fetch_model.sh mlx-community/$m models/$m; done
.venv/bin/python -m pytest -q tests                  # no GPU needed
./scripts/preflight.sh && ./scripts/finalize.sh      # recompute the summaries from results/raw
```
Each amendment in `PREREGISTRATION.md` names the script that ran it (`scripts/pipeline_*.sh`, `experiments/exp*.py`)
and the analysis that summarizes it (`analysis/exp*_summary.py`). The NVIDIA kits run on Linux with an RTX 3090 or
3090 Ti (`scripts/gpu3090_kit/README.md`). The llama.cpp cross-check needs `brew install llama.cpp` and the official
Qwen GGUF files in `models/gguf/` (see `experiments/exp13_llamacpp_crosscheck.py`).

**Not included:** model weights (pinned Hugging Face revisions and hashes are recorded) and the public datasets: Azure LLM
inference traces (github.com/Azure/AzurePublicDataset, `data/AzureLLMInferenceTrace_{conv,code}.csv` into
`results/data/azure/`), MMLU (`cais/mmlu`, all/test and dev parquet, into `results/data/mmlu/`) and WikiText-103
(fetched by `scripts/second_device_kit.sh`); the NVIDIA kit expects copies of the last two in
`scripts/gpu3090_kit/code/results/data/`. Also not included: the manuscript sources, figure scripts and figures, and
the two archives as returned from the NVIDIA machine (all their result files are under `results/gpu3090ti/`).
Local absolute paths in logs read `/Users/USER/...`.

**Safety:** wired ballast can kernel-panic a Mac (three runs did, all at 14.88-14.89 GiB wired of 16). Read `RUNBOOK.md`
first; every stress cell must pass `umsched/safety.py` (predicted wired memory <= 13 GiB), and run stress experiments only
on a machine whose work is saved.

## License and citation
Code: MIT (`LICENSE`). Data produced by this study: CC BY 4.0 (`LICENSE-DATA.md`). Cite as in `CITATION.cff`.
