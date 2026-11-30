# 3090 results summary (auto-generated; the authors check every number again on the Mac)

## Predictions

- G1: PASS
- G2: FAIL
- G3: PASS
- G5: PASS
- G4: PASS
- G6: PASS
- C1: FAIL
- C2: FAIL
- C3: FAIL
- C4: PASS

## T1 KV precision, per model (dNLL vs 16-bit; ratio = key-channel max/median)

| model | group | ratio | 8b 2K | 8b 8K | 4b 2K | 4b 8K | k8v4 2K | k4v8 2K | sink16 2K | kchan 2K | kchan 8K | MMLU 16/8/4 | passkey 16/8/4 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3-0.6B | earlier (Amend. 21/24) | 15.1 | +0.012 | -0.006 | +2.655 | +4.219 | +0.013 | +2.623 | +2.611 | +0.003 | -0.010 | 0.43/0.44/0.35 | 1.00/1.00/0.00 |
| Llama-3.2-1B-Instruct | earlier (Amend. 21/24) | 2.9 | +0.000 | +0.000 | +0.092 | +0.110 | +0.008 | +0.081 | +0.082 | +0.016 | +0.006 | 0.46/0.47/0.41 | 1.00/1.00/1.00 |
| Qwen3-1.7B | earlier (Amend. 21/24) | 13.9 | +0.000 | +0.007 | +2.819 | +3.337 | +0.002 | +2.922 | +2.808 | +0.009 | +0.013 | 0.54/0.55/0.51 | 1.00/1.00/0.00 |
| Qwen3-4B | earlier (Amend. 21/24) | 7.4 | -0.001 | +0.003 | +0.484 | +0.224 | -0.005 | +0.477 | +0.455 | -0.009 | -0.000 | 0.66/0.66/0.63 | 1.00/1.00/0.97 |
| Qwen3-8B | new | 6.9 | +0.002 | +0.000 | +0.053 | -0.019 | +0.002 | +0.044 | +0.051 | -0.004 | -0.002 | 0.75/0.75/0.75 | 1.00/1.00/1.00 |
| Qwen2.5-1.5B-Instruct | new | 6.6 | +0.011 | +0.002 | +6.535 | +7.990 | +0.016 | +6.563 | +6.555 | +0.004 | +0.005 | 0.55/0.56/0.28 | 1.00/1.00/0.00 |
| Phi-4-mini-instruct | new | 3.5 | +0.000 | -0.010 | +0.021 | -0.045 | +0.005 | +0.020 | +0.011 | +0.010 | -0.041 | 0.64/0.66/0.67 | 0.00/0.00/0.00 |
| granite-3.3-2b-instruct | new | 3.8 | -0.000 | -0.003 | +0.029 | +0.066 | +0.003 | +0.032 | +0.034 | -0.002 | -0.001 | 0.48/0.48/0.49 | 1.00/1.00/1.00 |
| SmolLM3-3B | new | 3.2 | -0.000 | +0.002 | +0.014 | +0.031 | +0.004 | +0.021 | +0.011 | +0.003 | -0.004 | 0.60/0.61/0.60 | 1.00/1.00/1.00 |

## T2 / T3 / T4 (see summary.json for all numbers)

```
{
 "T2": {
  "rows": 192,
  "ok": 174,
  "errors": [
   "RuntimeError: Cache thrashing is happening, please set the environment variable MLX_CUDA_SDPA_CACHE_SIZE to a larger value than 256 to fix degraded performance.",
   "skipped after earlier error: RuntimeError: Cache thrashing is happening, please set the environment variable MLX_CUDA_SDPA_CACHE_SIZE to a larger value than 256 to fix degraded performance."
  ],
  "versions": [
   {
    "mlx": "0.32.3",
    "mlx_lm": "0.32.0",
    "device": "Device(gpu, 0)"
   }
  ],
  "peak_over_weights_8k": {
   "extractor": {
    "256": 0.5354,
    "512": 0.6676,
    "1024": 0.945,
    "2048": 1.3008
   },
   "reasoner": {
    "256": NaN,
    "512": 1.7468,
    "1024": 2.0398,
    "2048": 2.2752
   },
   "router": {
    "256": 1.2259,
    "512": 1.2952,
    "1024": 1.4339,
    "2048": 1.7113
   },
   "summarizer": {
    "256": 1.2696,
    "512": 1.3829,
    "1024": 1.6095,
    "2048": 1.8673
   }
  },
  "C2": {
   "beta_bytes_per_score": 1.3743968096039447,
   "r2": 0.018861252949237017,
   "n": 39
  },
  "C2_descriptive_two_term": {
   "alpha_bytes_per_chunk_token": 378379.2555631276,
   "beta": 0.05650774252204873,
   "r2": 0.7752431562397076
  },
  "C3_slopes": {
   "extractor": {
    "slope_bytes_per_token": 20879.70730516385,
    "kv_bytes_per_token": 32768.0,
    "ratio": 0.637198098912471
   },
   "reasoner": {
    "slope_bytes_per_token": 150466.2767857144,
    "kv_bytes_per_token": 147456.0,
    "ratio": 1.0204147459968695
   },
   "router": {
    "slope_bytes_per_token": 142876.97306116615,
    "kv_bytes_per_token": 114688.0,
    "ratio": 1.2457883393307596
   },
   "summarizer": {
    "slope_bytes_per_token": 127604.38576600607,
    "kv_bytes_per_token": 114688.0,
    "ratio": 1.1126219462019225
   }
  },
  "C4": {
   "refit_median_abs_gib": 0.041332336595734875,
   "mac_analytic_median_abs_gib": 0.4306246838532388,
   "n": 12
  },
  "predictions": {
   "C1": "FAIL",
   "C2": "FAIL",
   "C3": "FAIL",
   "C4": "PASS"
  }
 },
 "T3": {
  "versions": [
   {
    "mlx": "0.32.5",
    "mlx_lm": "0.32.2",
    "device": "Device(gpu, 0)"
   }
  ],
  "ok_by_bits": {
   "8": {
    "sum": 0,
    "count": 64
   },
   "16": {
    "sum": 64,
    "count": 64
   }
  },
  "first_error_by_bits": {
   "8": "RuntimeError: [quantized_matmul] No implementation for problem shape: 2047x4095x128x16, transpose: true, activation: bfloat16, bits: 8, group size: 64, mode: \"affine\"."
  },
  "peak_over_weights": [
   {
    "model": "extractor",
    "ctx": 4096,
    "bits": 16,
    "step": 256,
    "peak_over_weights_gb": 0.3336
   },
   {
    "model": "extractor",
    "ctx": 4096,
    "bits": 16,
    "step": 512,
    "peak_over_weights_gb": 0.4723
   },
   {
    "model": "extractor",
    "ctx": 4096,
    "bits": 16,
    "step": 1024,
    "peak_over_weights_gb": 0.8546
   },
   {
    "model": "extractor",
    "ctx": 4096,
    "bits": 16,
    "step": 2048,
    "peak_over_weights_gb": 1.2362
   },
   {
    "model": "extractor",
    "ctx": 8192,
    "bits": 16,
    "step": 256,
    "peak_over_weights_gb": 0.5354
   },
   {
    "model": "extractor",
    "ctx": 8192,
    "bits": 16,
    "step": 512,
    "peak_over_weights_gb": 0.6676
   },
   {
    "model": "extractor",
    "ctx": 8192,
    "bits": 16,
    "step": 1024,
    "peak_over_weights_gb": 0.945
   },
   {
    "model": "extractor",
    "ctx": 8192,
    "bits": 16,
    "step": 2048,
    "peak_over_weights_gb": 1.3008
   },
   {
    "model": "reasoner",
    "ctx": 4096,
    "bits": 16,
    "step": 256,
    "peak_over_weights_gb": 0.8733
   },
   {
    "model": "reasoner",
    "ctx": 4096,
    "bits": 16,
    "step": 512,
    "peak_over_weights_gb": 1.0437
   },
   {
    "model": "reasoner",
    "ctx": 4096,
    "bits": 16,
    "step": 1024,
    "peak_over_weights_gb": 1.3894
   },
   {
    "model": "reasoner",
    "ctx": 4096,
    "bits": 16,
    "step": 2048,
    "peak_over_weights_gb": 1.6248
   },
   {
    "model": "reasoner",
    "ctx": 8192,
    "bits": 16,
    "step": 256,
    "peak_over_weights_gb": 1.5764
   },
   {
    "model": "reasoner",
    "ctx": 8192,
    "bits": 16,
    "step": 512,
    "peak_over_weights_gb": 1.7468
   },
   {
    "model": "reasoner",
    "ctx": 8192,
    "bits": 16,
    "step": 1024,
    "peak_over_weights_gb": 2.0398
   },
   {
    "model": "reasoner",
    "ctx": 8192,
    "bits": 16,
    "step": 2048,
    "peak_over_weights_gb": 2.2752
   },
   {
    "model": "router",
    "ctx": 4096,
    "bits": 16,
    "step": 256,
    "peak_over_weights_gb": 0.6531
   },
   {
    "model": "router",
    "ctx": 4096,
    "bits": 16,
    "step": 512,
    "peak_over_weights_gb": 0.7171
   },
   {
    "model": "router",
    "ctx": 4096,
    "bits": 16,
    "step": 1024,
    "peak_over_weights_gb": 0.8558
   },
   {
    "model": "router",
    "ctx": 4096,
    "bits": 16,
    "step": 2048,
    "peak_over_weights_gb": 1.1369
   },
   {
    "model": "router",
    "ctx": 8192,
    "bits": 16,
    "step": 256,
    "peak_over_weights_gb": 1.2259
   },
   {
    "model": "router",
    "ctx": 8192,
    "bits": 16,
    "step": 512,
    "peak_over_weights_gb": 1.2952
   },
   {
    "model": "router",
    "ctx": 8192,
    "bits": 16,
    "step": 1024,
    "peak_over_weights_gb": 1.4339
   },
   {
    "model": "router",
    "ctx": 8192,
    "bits": 16,
    "step": 2048,
    "peak_over_weights_gb": 1.7113
   },
   {
    "model": "summarizer",
    "ctx": 4096,
    "bits": 16,
    "step": 256,
    "peak_over_weights_gb": 0.6915
   },
   {
    "model": "summarizer",
    "ctx": 4096,
    "bits": 16,
    "step": 512,
    "peak_over_weights_gb": 0.8047
   },
   {
    "model": "summarizer",
    "ctx": 4096,
    "bits": 16,
    "step": 1024,
    "peak_over_weights_gb": 1.0313
   },
   {
    "model": "summarizer",
    "ctx": 4096,
    "bits": 16,
    "step": 2048,
    "peak_over_weights_gb": 1.3672
   },
   {
    "model": "summarizer",
    "ctx": 8192,
    "bits": 16,
    "step": 256,
    "peak_over_weights_gb": 1.2696
   },
   {
    "model": "summarizer",
    "ctx": 8192,
    "bits": 16,
    "step": 512,
    "peak_over_weights_gb": 1.3829
   },
   {
    "model": "summarizer",
    "ctx": 8192,
    "bits": 16,
    "step": 1024,
    "peak_over_weights_gb": 1.6095
   },
   {
    "model": "summarizer",
    "ctx": 8192,
    "bits": 16,
    "step": 2048,
    "peak_over_weights_gb": 1.8673
   }
  ]
 },
 "T4": {
  "extractor": {
   "n": 20,
   "stock_excess": 1.7749843426048755,
   "ci": [
    1.5527520900219678,
    2.0023208093456923
   ],
   "full": 2.350809210538864,
   "pinned_cuda_stock_excess": 1.7948150865733623,
   "pinned_mac_stock_excess": 1.7746871903538703
  },
  "reasoner": {
   "n": 20,
   "stock_excess": -0.01394839808344841,
   "ci": [
    -0.09002905109897257,
    0.060546073950827166
   ],
   "full": 2.419259426742792,
   "pinned_cuda_stock_excess": -0.012659348547458649,
   "pinned_mac_stock_excess": -0.001533791422843933
  },
  "router": {
   "n": 20,
   "stock_excess": 0.5170440755784511,
   "ci": [
    0.3822686820104718,
    0.6591371388919653
   ],
   "full": 2.8659185118973256,
   "pinned_cuda_stock_excess": 0.5237666837871074,
   "pinned_mac_stock_excess": 0.5119157172739506
  },
  "summarizer": {
   "n": 20,
   "stock_excess": 0.17093127816915513,
   "ci": [
    0.042092866785824294,
    0.300289801210165
   ],
   "full": 2.7045777067542076,
   "pinned_cuda_stock_excess": 0.1550871327519417,
   "pinned_mac_stock_excess": 0.14682085812091827
  }
 }
}
```
