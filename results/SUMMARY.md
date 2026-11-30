# Results summary (generated 2026-11-02 18:41)

## Gate 1 -- cliff existence (single target, exp01)

### exp01_ballasttest_1791136145
```
cells=1 requests_ok=1 errors=0 aborted_cells=0
slowdown cliff cells (ctx, ballast, mean_ratio, p95_ratio): none
GATE 1: INCONCLUSIVE -- only 1 ballast level(s); the criterion compares across levels. Not evidence of 'no cliff'.
```

### exp01_cliff_uncensored_1791141159
```
cells=5 requests_ok=10 errors=0 aborted_cells=0
slowdown cliff cells (ctx, ballast, mean_ratio, p95_ratio): none
GATE 1: FAIL (slowdown=False, hard_failure=False, levels=3)
```

### exp01_esc_b3_1791139866
```
cells=3 requests_ok=6 errors=0 aborted_cells=0
slowdown cliff cells (ctx, ballast, mean_ratio, p95_ratio): none
GATE 1: INCONCLUSIVE -- only 1 ballast level(s); the criterion compares across levels. Not evidence of 'no cliff'.
```

### exp01_esc_b4_1791140034
```
cells=3 requests_ok=6 errors=0 aborted_cells=0
slowdown cliff cells (ctx, ballast, mean_ratio, p95_ratio): none
GATE 1: INCONCLUSIVE -- only 1 ballast level(s); the criterion compares across levels. Not evidence of 'no cliff'.
```

### exp01_esc_b5_1791140201
```
cells=3 requests_ok=6 errors=0 aborted_cells=0
slowdown cliff cells (ctx, ballast, mean_ratio, p95_ratio): none
GATE 1: INCONCLUSIVE -- only 1 ballast level(s); the criterion compares across levels. Not evidence of 'no cliff'.
```

### exp01_esc_b6_1791140369
```
cells=3 requests_ok=4 errors=1 aborted_cells=1
slowdown cliff cells (ctx, ballast, mean_ratio, p95_ratio): none
failure cells:
     cell              error
b6_c16384 swap 5.0 GiB > cap
GATE 1: PASS (slowdown=False, hard_failure=True, levels=1)
```

### exp01_esc_b7_1791140530
```
cells=3 requests_ok=4 errors=1 aborted_cells=1
slowdown cliff cells (ctx, ballast, mean_ratio, p95_ratio): none
failure cells:
     cell              error
b7_c16384 swap 4.8 GiB > cap
GATE 1: PASS (slowdown=False, hard_failure=True, levels=1)
```

### exp01_gate0_1791136768
```
cells=3 requests_ok=6 errors=0 aborted_cells=0
slowdown cliff cells (ctx, ballast, mean_ratio, p95_ratio): none
GATE 1: INCONCLUSIVE -- only 1 ballast level(s); the criterion compares across levels. Not evidence of 'no cliff'.
```

### exp01_gate1_degraded_1791139372
```
cells=9 requests_ok=18 errors=0 aborted_cells=0
slowdown cliff cells (ctx, ballast, mean_ratio, p95_ratio): none
GATE 1: FAIL (slowdown=False, hard_failure=False, levels=3)
```

### exp01_recipe_fp16_1791221125
```
cells=2 requests_ok=4 errors=0 aborted_cells=0
slowdown cliff cells (ctx, ballast, mean_ratio, p95_ratio): none
GATE 1: INCONCLUSIVE -- only 1 ballast level(s); the criterion compares across levels. Not evidence of 'no cliff'.
```

### exp01_recipe_kv8_s2048_1791221251
```
cells=1 requests_ok=2 errors=0 aborted_cells=0
slowdown cliff cells (ctx, ballast, mean_ratio, p95_ratio): none
GATE 1: INCONCLUSIVE -- only 1 ballast level(s); the criterion compares across levels. Not evidence of 'no cliff'.
```

### exp01_smoke_1791135808
```
cells=1 requests_ok=2 errors=0 aborted_cells=0
slowdown cliff cells (ctx, ballast, mean_ratio, p95_ratio): none
GATE 1: INCONCLUSIVE -- only 1 ballast level(s); the criterion compares across levels. Not evidence of 'no cliff'.
```

## Overcommit fit
```
{
 "n_cells": 25,
 "rho_min": 0.4746404862380033,
 "rho_max_observed": 1.2835422480151897,
 "failures": [
  {
   "cell": "b7_c16384",
   "rho": 1.2835422480151897
  },
  {
   "cell": "b5_c16384",
   "rho": 0.9254637276992663
  }
 ],
 "cliff": "none_in_slowdown",
 "rho_star": null,
 "kappa": 0.0,
 "fail_rho": 0.9254637276992663,
 "max_ratio": 1.0607196661950176
}
```

## KV quality (dNLL vs full fp16 cache; bound 0.05)

| model      |   ctx | config     |   n |   dnll |     lo |    hi | passes_bound   |
|:-----------|------:|:-----------|----:|-------:|-------:|------:|:---------------|
| extractor  |  2048 | kv8bit     |  20 |  0     | -0.001 | 0.002 | True           |
| extractor  |  2048 | kv4bit     |  20 |  0.146 |  0.116 | 0.178 | False          |
| extractor  |  8192 | kv8bit     |  20 |  0.001 | -0.001 | 0.002 | True           |
| extractor  |  8192 | kv4bit     |  20 |  0.194 |  0.15  | 0.238 | False          |
| reasoner   |  2048 | kv8bit     |  20 | -0.007 | -0.018 | 0.003 | True           |
| reasoner   |  2048 | kv4bit     |  20 |  0.509 |  0.414 | 0.606 | False          |
| reasoner   |  8192 | kv8bit     |  20 |  0.004 | -0     | 0.009 | True           |
| reasoner   |  8192 | kv4bit     |  20 |  0.28  |  0.225 | 0.341 | False          |
| router     |  2048 | kv8bit     |  40 |  0.014 |  0.008 | 0.02  | True           |
| router     |  2048 | kv4bit     |  40 |  2.986 |  2.859 | 3.106 | False          |
| router     |  8192 | kv8bit     |  40 |  0.006 | -0.005 | 0.017 | True           |
| router     |  8192 | kv4bit     |  40 |  4.255 |  4.072 | 4.449 | False          |
| summarizer |  2048 | kv8bit     |  20 |  0.008 | -0.005 | 0.021 | True           |
| summarizer |  2048 | kv4bit     |  20 |  3.648 |  3.31  | 4.02  | False          |
| summarizer |  8192 | kv8bit     |  20 |  0.007 | -0.007 | 0.021 | True           |
| summarizer |  8192 | kv4bit     |  20 |  3.616 |  3.444 | 3.782 | False          |
| extractor  |  8192 | window2048 |  20 |  1.736 |  1.51  | 1.974 | False          |
| extractor  |  8192 | window4096 |  20 |  1.763 |  1.54  | 1.999 | False          |
| reasoner   |  8192 | window2048 |  20 | -0.034 | -0.112 | 0.039 | True           |
| reasoner   |  8192 | window4096 |  20 |  0.016 | -0.057 | 0.084 | False          |
| router     |  8192 | window2048 |  40 |  0.581 |  0.473 | 0.693 | False          |
| router     |  8192 | window4096 |  40 |  0.547 |  0.449 | 0.649 | False          |
| summarizer |  8192 | window2048 |  20 |  0.085 | -0.012 | 0.2   | False          |
| summarizer |  8192 | window4096 |  20 |  0.212 |  0.097 | 0.337 | False          |

## exp03_explore_b4

|   ballast |   load | policy               |   n |   slo |   ttft_p95_ms |   goodput |   shed |   err |   abort |
|----------:|-------:|:---------------------|----:|------:|--------------:|----------:|-------:|------:|--------:|
|         4 |      1 | lod_2.4              |   5 | 0.569 |      14760    |    54.334 |      0 |     0 |       0 |
|         4 |      1 | lod_2.8              |   5 | 0.633 |      12606.7  |    54.364 |      0 |     0 |       0 |
|         4 |      1 | lod_3.2              |   5 | 0.663 |       9530.03 |    54.584 |      0 |     0 |       0 |
|         4 |      1 | lod_3.6              |   5 | 0.743 |       8472.61 |    54.734 |      0 |     0 |       0 |
|         4 |      1 | pa_wired             |   5 | 0.621 |       4430.78 |    51.665 |      2 |     0 |       1 |
|         4 |      1 | pa_wired_14          |   5 | 0.775 |       5204.3  |    55.669 |      2 |     0 |       0 |
|         4 |      1 | pressure_aware_tuned |   5 | 0.772 |       5059.82 |    55.655 |      2 |     0 |       0 |
|         4 |      1 | unmanaged            |   5 | 0.817 |       6090.18 |    55.075 |      0 |     0 |       0 |

Victim (foreground app) stall metrics:

|   ballast |   load | policy               |   v_cold_p99_ms |   v_cold_max_ms |   v_cold_gt5ms |   v_hot_p99_ms |
|----------:|-------:|:---------------------|----------------:|----------------:|---------------:|---------------:|
|         4 |      1 | lod_2.4              |           0.068 |           1.422 |          0     |          0.178 |
|         4 |      1 | lod_2.8              |           0.804 |           9.84  |          0     |          0.213 |
|         4 |      1 | lod_3.2              |           0.442 |           3.412 |          0     |          0.428 |
|         4 |      1 | lod_3.6              |           0.487 |           6.668 |          0     |          0.303 |
|         4 |      1 | pa_wired             |           5.439 |          39.995 |          0.003 |          1.412 |
|         4 |      1 | pa_wired_14          |           3.277 |          21.805 |          0.002 |          0.962 |
|         4 |      1 | pressure_aware_tuned |           3.032 |          46.002 |          0.001 |          0.053 |
|         4 |      1 | unmanaged            |           3.195 |          45.229 |          0.001 |          0.052 |

Gate 2:
```
FAIL
   ballast best_baseline  base_slo   our_slo      diff  n_seeds  p_seed  p_pooled_superseded    win
0      4.0     unmanaged  0.817079  0.771697 -0.045382        5  0.1875                  NaN  False
```

## exp03_explore_b5

|   ballast |   load | policy      |   n |   slo |   ttft_p95_ms |   goodput |   shed |   err |   abort |
|----------:|-------:|:------------|----:|------:|--------------:|----------:|-------:|------:|--------:|
|         5 |      1 | pa_wired    |   3 | 0.781 |       4612.57 |    53.381 |      2 |     0 |       0 |
|         5 |      1 | pa_wired_14 |   3 | 0.768 |       4919.35 |    53.907 |      2 |     0 |       0 |

Victim (foreground app) stall metrics:

|   ballast |   load | policy      |   v_cold_p99_ms |   v_cold_max_ms |   v_cold_gt5ms |   v_hot_p99_ms |
|----------:|-------:|:------------|----------------:|----------------:|---------------:|---------------:|
|         5 |      1 | pa_wired    |           4.436 |          18.118 |          0.002 |          0.483 |
|         5 |      1 | pa_wired_14 |           4.228 |          47.4   |          0.003 |          0.913 |

## exp03_gate1b

|   ballast |   load | policy    |   n |   slo |   ttft_p95_ms |   goodput |   shed |   err |   abort |
|----------:|-------:|:----------|----:|------:|--------------:|----------:|-------:|------:|--------:|
|         0 |      1 | idle      |   1 | 0     |        nan    |     0     |      0 |     0 |       0 |
|         0 |      1 | unmanaged |   1 | 0.882 |       2642.35 |    61.759 |      0 |     0 |       0 |
|         3 |      1 | idle      |   1 | 0     |        nan    |     0     |      0 |     0 |       0 |
|         3 |      1 | unmanaged |   1 | 0.882 |       2611.05 |    61.748 |      0 |     0 |       0 |
|         5 |      1 | idle      |   1 | 0     |        nan    |     0     |      0 |     0 |       0 |
|         5 |      1 | unmanaged |   1 | 0.894 |       2556.72 |    61.745 |      0 |     0 |       0 |

Victim (foreground app) stall metrics:

|   ballast |   load | policy    |   v_cold_p99_ms |   v_cold_max_ms |   v_cold_gt5ms |   v_hot_p99_ms |
|----------:|-------:|:----------|----------------:|----------------:|---------------:|---------------:|
|         0 |      1 | idle      |           0.013 |           0.015 |          0     |          0.01  |
|         0 |      1 | unmanaged |           0.024 |          14.346 |          0.001 |          0.032 |
|         3 |      1 | idle      |           0.013 |           0.015 |          0     |          0.007 |
|         3 |      1 | unmanaged |           2.675 |           4.018 |          0     |          0.032 |
|         5 |      1 | idle      |           0.01  |           0.013 |          0     |          0.008 |
|         5 |      1 | unmanaged |           3.648 |           9.439 |          0.001 |          0.382 |

## exp03_heldout_hw

|   ballast |   load | policy               |   n |   slo |   ttft_p95_ms |   goodput |   shed |   err |   abort |
|----------:|-------:|:---------------------|----:|------:|--------------:|----------:|-------:|------:|--------:|
|         4 |    1   | edf_cap2             |   5 | 0.621 |      10787.2  |    57.839 |      0 |     0 |       0 |
|         4 |    1   | fixedkv8             |   5 | 0.831 |      11347.9  |    58.073 |      0 |     0 |       0 |
|         4 |    1   | load_on_demand       |   5 | 0.654 |      22730.6  |    56.812 |      0 |     0 |       0 |
|         4 |    1   | pressure_aware       |   5 | 0.682 |      11102.3  |    58.016 |      1 |     0 |       0 |
|         4 |    1   | pressure_aware_tuned |   5 | 0.71  |       9965.84 |    58.097 |      1 |     0 |       0 |
|         4 |    1   | static_partition     |   5 | 0.811 |      11549.9  |    57.758 |      0 |     0 |       0 |
|         4 |    1   | unmanaged            |   5 | 0.811 |      11875.4  |    57.621 |      0 |     0 |       0 |
|         4 |    1   | window4096           |   5 | 0.811 |      11596.9  |    57.716 |      0 |     0 |       0 |
|         4 |    1.5 | edf_cap2             |   5 | 0.264 |      23218.7  |    75.979 |      0 |     0 |       0 |
|         4 |    1.5 | fixedkv8             |   5 | 0.555 |      23303.8  |    76.381 |      0 |     0 |       0 |
|         4 |    1.5 | load_on_demand       |   5 | 0.498 |      36906.8  |    73.852 |      0 |     0 |       0 |
|         4 |    1.5 | pressure_aware       |   5 | 0.354 |      16551.9  |    76.317 |      8 |     0 |       0 |
|         4 |    1.5 | pressure_aware_tuned |   5 | 0.385 |      15966.5  |    76.706 |      9 |     0 |       0 |
|         4 |    1.5 | static_partition     |   5 | 0.561 |      24485.5  |    75.583 |      0 |     0 |       0 |
|         4 |    1.5 | unmanaged            |   5 | 0.563 |      24471    |    75.651 |      0 |     0 |       0 |
|         4 |    1.5 | window4096           |   5 | 0.565 |      24511.1  |    75.67  |      0 |     0 |       0 |

Victim (foreground app) stall metrics:

|   ballast |   load | policy               |   v_cold_p99_ms |   v_cold_max_ms |   v_cold_gt5ms |   v_hot_p99_ms |
|----------:|-------:|:---------------------|----------------:|----------------:|---------------:|---------------:|
|         4 |    1   | edf_cap2             |           3.817 |          14.304 |          0.002 |          0.097 |
|         4 |    1   | fixedkv8             |           2.156 |           5.019 |          0     |          0.099 |
|         4 |    1   | load_on_demand       |           0.052 |           0.692 |          0     |          0.038 |
|         4 |    1   | pressure_aware       |           3.339 |           4.669 |          0.001 |          0.422 |
|         4 |    1   | pressure_aware_tuned |           3.768 |          11.242 |          0     |          0.097 |
|         4 |    1   | static_partition     |           4.053 |          11.411 |          0.001 |          0.391 |
|         4 |    1   | unmanaged            |           3.323 |           7.934 |          0.001 |          0.149 |
|         4 |    1   | window4096           |           3.491 |          11.531 |          0.001 |          0.23  |
|         4 |    1.5 | edf_cap2             |           2.685 |          26.28  |          0.001 |          0.035 |
|         4 |    1.5 | fixedkv8             |           2.088 |           8.075 |          0     |          0.096 |
|         4 |    1.5 | load_on_demand       |           0.034 |           4.335 |          0     |          0.017 |
|         4 |    1.5 | pressure_aware       |           2.459 |          22.789 |          0.001 |          0.083 |
|         4 |    1.5 | pressure_aware_tuned |           3.062 |           4.688 |          0.001 |          0.089 |
|         4 |    1.5 | static_partition     |           3.46  |           8.241 |          0.001 |          0.035 |
|         4 |    1.5 | unmanaged            |           3.953 |           8.585 |          0.001 |          0.043 |
|         4 |    1.5 | window4096           |           3.142 |          16.996 |          0.001 |          0.031 |

Gate 2:
```
FAIL
   ballast best_baseline  base_slo   our_slo      diff  n_seeds  p_seed  p_pooled_superseded    win
0      4.0      fixedkv8  0.693318  0.547435 -0.145884        5  0.0625             0.001953  False
```

## exp03_heldout_hw_b5

|   ballast |   load | policy               |   n |   slo |   ttft_p95_ms |   goodput |   shed |   err |   abort |
|----------:|-------:|:---------------------|----:|------:|--------------:|----------:|-------:|------:|--------:|
|         5 |      1 | edf_cap2             |   5 | 0.594 |       11220.9 |    57.869 |      0 |     0 |       0 |
|         5 |      1 | pressure_aware_tuned |   5 | 0.707 |       10298.1 |    58.043 |      1 |     0 |       0 |

Victim (foreground app) stall metrics:

|   ballast |   load | policy               |   v_cold_p99_ms |   v_cold_max_ms |   v_cold_gt5ms |   v_hot_p99_ms |
|----------:|-------:|:---------------------|----------------:|----------------:|---------------:|---------------:|
|         5 |      1 | edf_cap2             |           4.299 |          23.788 |          0.002 |          0.605 |
|         5 |      1 | pressure_aware_tuned |           4.484 |          14.525 |          0.002 |          0.316 |

## exp03_heldout_hw_fixwin

|   ballast |   load | policy           |   n |   slo |   ttft_p95_ms |   goodput |   shed |   err |   abort |
|----------:|-------:|:-----------------|----:|------:|--------------:|----------:|-------:|------:|--------:|
|         4 |    1   | static_partition |   5 | 0.822 |       10823.5 |    57.734 |      0 |     0 |       0 |
|         4 |    1   | window4096       |   5 | 0.827 |       10944.9 |    57.728 |      0 |     0 |       0 |
|         4 |    1.5 | static_partition |   5 | 0.546 |       26182.5 |    75.452 |      0 |     0 |       0 |
|         4 |    1.5 | window4096       |   5 | 0.569 |       25653.9 |    75.616 |      0 |     0 |       0 |

Victim (foreground app) stall metrics:

|   ballast |   load | policy           |   v_cold_p99_ms |   v_cold_max_ms |   v_cold_gt5ms |   v_hot_p99_ms |
|----------:|-------:|:-----------------|----------------:|----------------:|---------------:|---------------:|
|         4 |    1   | static_partition |           4.3   |          13.386 |          0.002 |          0.101 |
|         4 |    1   | window4096       |           4.124 |          15.573 |          0.001 |          0.3   |
|         4 |    1.5 | static_partition |           4.048 |           8.877 |          0.002 |          0.44  |
|         4 |    1.5 | window4096       |           3.847 |          26.718 |          0.001 |          0.702 |

## exp03_heldout_hw_merged

|   ballast |   load | policy               |   n |   slo |   ttft_p95_ms |   goodput |   shed |   err |   abort |
|----------:|-------:|:---------------------|----:|------:|--------------:|----------:|-------:|------:|--------:|
|         4 |    1   | edf_cap2             |   5 | 0.621 |      10787.2  |    57.839 |      0 |     0 |       0 |
|         4 |    1   | fixedkv8             |   5 | 0.831 |      11347.9  |    58.073 |      0 |     0 |       0 |
|         4 |    1   | load_on_demand       |   5 | 0.654 |      22730.6  |    56.812 |      0 |     0 |       0 |
|         4 |    1   | pressure_aware       |   5 | 0.682 |      11102.3  |    58.016 |      1 |     0 |       0 |
|         4 |    1   | pressure_aware_tuned |   5 | 0.71  |       9965.84 |    58.097 |      1 |     0 |       0 |
|         4 |    1   | static_partition     |   5 | 0.822 |      10823.5  |    57.734 |      0 |     0 |       0 |
|         4 |    1   | unmanaged            |   5 | 0.811 |      11875.4  |    57.621 |      0 |     0 |       0 |
|         4 |    1   | window4096           |   5 | 0.827 |      10944.9  |    57.728 |      0 |     0 |       0 |
|         4 |    1.5 | edf_cap2             |   5 | 0.264 |      23218.7  |    75.979 |      0 |     0 |       0 |
|         4 |    1.5 | fixedkv8             |   5 | 0.555 |      23303.8  |    76.381 |      0 |     0 |       0 |
|         4 |    1.5 | load_on_demand       |   5 | 0.498 |      36906.8  |    73.852 |      0 |     0 |       0 |
|         4 |    1.5 | pressure_aware       |   5 | 0.354 |      16551.9  |    76.317 |      8 |     0 |       0 |
|         4 |    1.5 | pressure_aware_tuned |   5 | 0.385 |      15966.5  |    76.706 |      9 |     0 |       0 |
|         4 |    1.5 | static_partition     |   5 | 0.546 |      26182.5  |    75.452 |      0 |     0 |       0 |
|         4 |    1.5 | unmanaged            |   5 | 0.563 |      24471    |    75.651 |      0 |     0 |       0 |
|         4 |    1.5 | window4096           |   5 | 0.569 |      25653.9  |    75.616 |      0 |     0 |       0 |

Victim (foreground app) stall metrics:

|   ballast |   load | policy               |   v_cold_p99_ms |   v_cold_max_ms |   v_cold_gt5ms |   v_hot_p99_ms |
|----------:|-------:|:---------------------|----------------:|----------------:|---------------:|---------------:|
|         4 |    1   | edf_cap2             |           3.817 |          14.304 |          0.002 |          0.097 |
|         4 |    1   | fixedkv8             |           2.156 |           5.019 |          0     |          0.099 |
|         4 |    1   | load_on_demand       |           0.052 |           0.692 |          0     |          0.038 |
|         4 |    1   | pressure_aware       |           3.339 |           4.669 |          0.001 |          0.422 |
|         4 |    1   | pressure_aware_tuned |           3.768 |          11.242 |          0     |          0.097 |
|         4 |    1   | static_partition     |           4.3   |          13.386 |          0.002 |          0.101 |
|         4 |    1   | unmanaged            |           3.323 |           7.934 |          0.001 |          0.149 |
|         4 |    1   | window4096           |           4.124 |          15.573 |          0.001 |          0.3   |
|         4 |    1.5 | edf_cap2             |           2.685 |          26.28  |          0.001 |          0.035 |
|         4 |    1.5 | fixedkv8             |           2.088 |           8.075 |          0     |          0.096 |
|         4 |    1.5 | load_on_demand       |           0.034 |           4.335 |          0     |          0.017 |
|         4 |    1.5 | pressure_aware       |           2.459 |          22.789 |          0.001 |          0.083 |
|         4 |    1.5 | pressure_aware_tuned |           3.062 |           4.688 |          0.001 |          0.089 |
|         4 |    1.5 | static_partition     |           4.048 |           8.877 |          0.002 |          0.44  |
|         4 |    1.5 | unmanaged            |           3.953 |           8.585 |          0.001 |          0.043 |
|         4 |    1.5 | window4096           |           3.847 |          26.718 |          0.001 |          0.702 |

Gate 2:
```
FAIL
   ballast best_baseline  base_slo   our_slo      diff  n_seeds  p_seed  p_pooled_superseded    win
0      4.0    window4096  0.697797  0.547435 -0.150362        5  0.0625             0.001953  False
```

## exp03_smoke2_1791137759

|   ballast |   load | policy           |   n |   slo |   ttft_p95_ms |   goodput |   shed |   err |   abort |
|----------:|-------:|:-----------------|----:|------:|--------------:|----------:|-------:|------:|--------:|
|         0 |      1 | load_on_demand   |   1 | 0.821 |      1424.03  |    70.705 |      0 |     0 |       0 |
|         0 |      1 | static_partition |   1 | 0.893 |      1043.29  |    69.644 |      0 |     0 |       0 |
|         0 |      1 | unmanaged        |   1 | 0.929 |      1042.58  |    70.211 |      0 |     0 |       0 |
|         0 |      1 | window4096       |   1 | 0.929 |       961.379 |    70.735 |      0 |     0 |       0 |

## exp03_smoke_1791136367

|   ballast |   load | policy         |   n |   slo |   ttft_p95_ms |   goodput |   shed |   err |   abort |
|----------:|-------:|:---------------|----:|------:|--------------:|----------:|-------:|------:|--------:|
|         0 |      1 | edf_cap2       |   1 |  0.92 |       1307.38 |    50.467 |      0 |     0 |       0 |
|         0 |      1 | fixedkv4       |   1 |  0.96 |       2117.79 |    50.039 |      0 |     0 |       0 |
|         0 |      1 | pressure_aware |   1 |  1    |       1215.27 |    50.519 |      0 |     0 |       0 |
|         0 |      1 | unmanaged      |   1 |  1    |       1337.33 |    50.492 |      0 |     0 |       0 |

## exp03_studyB_heldout

|   ballast |     load | policy       |   n |   slo |   ttft_p95_ms |   goodput |   shed |   err |   abort |
|----------:|---------:|:-------------|----:|------:|--------------:|----------:|-------:|------:|--------:|
|         3 | 0.666667 | ar_tuned     |   8 | 0.859 |       3236.17 |    24.171 |      0 |     0 |       0 |
|         3 | 0.666667 | ar_tuned_kv8 |   8 | 0.863 |       3193.83 |    24.195 |      0 |     0 |       0 |
|         3 | 0.666667 | lod_3.6      |   8 | 0.882 |       3005.31 |    24.217 |      0 |     0 |       0 |
|         3 | 0.666667 | unmanaged    |   8 | 0.962 |       2541.66 |    24.224 |      0 |     0 |       0 |
|         3 | 1        | ar_tuned     |   8 | 0.841 |       3824.14 |    37.169 |      0 |     0 |       0 |
|         3 | 1        | ar_tuned_kv8 |   8 | 0.868 |       3688.48 |    37.167 |      0 |     0 |       0 |
|         3 | 1        | idle         |   4 | 0     |        nan    |     0     |      0 |     0 |       0 |
|         3 | 1        | lod_3.6      |   8 | 0.853 |       4038.47 |    37.071 |      0 |     0 |       0 |
|         3 | 1        | unmanaged    |   8 | 0.939 |       3655.74 |    37.168 |      0 |     0 |       0 |

## exp03_studyB_tune

|   ballast |   load | policy      |   n |   slo |   ttft_p95_ms |   goodput |   shed |   err |   abort |
|----------:|-------:|:------------|----:|------:|--------------:|----------:|-------:|------:|--------:|
|         3 |      1 | ar_b2.8_x10 |   3 | 0.843 |       2551.46 |    45.317 |      0 |     0 |       0 |
|         3 |      1 | ar_b2.8_x30 |   3 | 0.793 |       2888.17 |    45.3   |      0 |     0 |       0 |
|         3 |      1 | ar_b3.2_x10 |   3 | 0.847 |       2944.32 |    45.304 |      0 |     0 |       0 |
|         3 |      1 | ar_b3.2_x30 |   3 | 0.849 |       2860.39 |    45.298 |      0 |     0 |       0 |
|         3 |      1 | ar_b3.6_x10 |   3 | 0.865 |       2770.59 |    45.306 |      0 |     0 |       0 |
|         3 |      1 | ar_b3.6_x30 |   3 | 0.823 |       2657.09 |    45.301 |      0 |     0 |       0 |
|         3 |      1 | unmanaged   |   3 | 0.91  |       2210.59 |    45.299 |      0 |     0 |       0 |

## Study B verdict (results/raw/exp03_studyB_heldout/studyB_verdict.json)

```
{
 "a": {
  "n_seeds": 8,
  "mean_rel_reduction": -0.17711405783738268,
  "p": 0.015625,
  "ar_c_on_p95": 1.145237955233938,
  "unm_c_on_p95": 0.9739717280811533,
  "ok": false
 },
 "b": {
  "n_seeds": 8,
  "mean_dslo": -0.10060028459245526,
  "ci_lo": -0.13293808570516685,
  "ci_hi": -0.0697803352521141,
  "ok": false
 },
 "c": {
  "n_seeds": 8,
  "dslo_vs_lod": -0.018000088161813213,
  "ar_red": -0.17711405783738268,
  "lod_red": -0.06670723472359921,
  "ok": false
 },
 "verdict": "H-B NOT SUPPORTED (failed: a,b,c)"
}
```

## Footprint predictor (held-out requests)

| predictor             | subset     |    n |   median_abs |   p95_abs |   bias |   under_p95 |
|:----------------------|:-----------|-----:|-------------:|----------:|-------:|------------:|
| analytic (controller) | ALL        | 4777 |        0.101 |     0.391 |  0.027 |       0.157 |
| analytic (controller) | router     | 2288 |        0.101 |     0.38  |  0.012 |       0.157 |
| analytic (controller) | extractor  |  988 |        0.049 |     0.41  |  0.075 |       0.089 |
| analytic (controller) | summarizer |  984 |        0.073 |     0.311 |  0.003 |       0.154 |
| analytic (controller) | reasoner   |  517 |        0.06  |     0.301 |  0.05  |       0.109 |
| analytic (controller) | bits=16    | 4111 |        0.101 |     0.39  |  0.037 |       0.105 |
| analytic (controller) | bits=8     |  666 |        0.157 |     0.409 | -0.029 |       0.184 |
| learned (this study)  | ALL        | 4777 |        0.018 |     0.146 | -0     |       0.087 |
| learned (this study)  | router     | 2288 |        0.008 |     0.049 | -0.004 |       0.026 |
| learned (this study)  | extractor  |  988 |        0.046 |     0.139 |  0     |       0.105 |
| learned (this study)  | summarizer |  984 |        0.065 |     0.165 |  0.005 |       0.087 |
| learned (this study)  | reasoner   |  517 |        0.05  |     0.218 |  0.003 |       0.1   |
| learned (this study)  | bits=16    | 4111 |        0.019 |     0.142 |  0.001 |       0.086 |
| learned (this study)  | bits=8     |  666 |        0.018 |     0.161 | -0.011 |       0.095 |

## Knob self-check (hardware)
```
{
 "per_model": [
  {
   "model": "router",
   "window_bounded": true,
   "window_len": 1024,
   "kv8_quantized": true,
   "eos_banned_exact": true,
   "unload_freed_frac": 1.0,
   "unload_ok": true
  },
  {
   "model": "extractor",
   "window_bounded": true,
   "window_len": 1024,
   "kv8_quantized": true,
   "eos_banned_exact": true,
   "unload_freed_frac": 1.0,
   "unload_ok": true
  },
  {
   "model": "summarizer",
   "window_bounded": true,
   "window_len": 1024,
   "kv8_quantized": true,
   "eos_banned_exact": true,
   "unload_freed_frac": 1.0,
   "unload_ok": true
  },
  {
   "model": "reasoner",
   "window_bounded": true,
   "window_len": 1024,
   "kv8_quantized": true,
   "eos_banned_exact": true,
   "unload_freed_frac": 1.0,
   "unload_ok": true
  }
 ],
 "worker_window_peak_gb": {
  "full": 1.5264492630958557,
  "window": 1.4014492593705654
 },
 "worker_window_ok": true,
 "failures": 0
}
```

## Known failures (not representable as cells)
```
[
  {
    "experiment": "exp01_cliff_uncensored",
    "ballast_gib": 7,
    "ctx": 16384,
    "target": "reasoner",
    "failure": "kernel_panic_watchdog_timeout",
    "evidence": "/Library/Logs/DiagnosticReports/Retired/panic-full-2026-10-05-105030.0002.panic (watchdogd no checkins for 91 s; wired ~14.9 GiB of 16 GiB); machine rebooted, boot time 2026-10-05 00:52:28 IST",
    "caveat": "Induced with 7 GiB of mlock-wired ballast, which cannot be compressed or swapped; a physically smaller device is not guaranteed to behave identically.",
    "wired_gib_at_panic": 14.89,
    "panic_type": "watchdog timeout (no checkins from watchdogd ~91 s)"
  },
  {
    "experiment": "exp01_recipe_kv8_s2048",
    "ballast_gib": 5,
    "ctx": 16384,
    "target": "reasoner",
    "kv_bits": 8,
    "prefill_step": 2048,
    "failure": "kernel_panic_reboot",
    "evidence": "machine rebooted at 2026-10-05 23:02:00 IST during the recipe hardware stage; panic report /Library/Logs/DiagnosticReports/Retired/panic-full-2026-10-06-113322.0002.panic (timestamp is report-processing time); only the 8K cell of this configuration had finished",
    "caveat": "Self-inflicted by experiment design: exp08 had already shown 8-bit KV with chunk 2048 peaks at 5.55 GiB above weights for a 16K prompt vs 2.69 GiB for 16-bit, i.e. +2.9 GiB of extra wired memory on top of a ballast level whose 16-bit run already reached 14.1 GiB wired.",
    "wired_gib_at_panic": 14.89,
    "panic_type": "watchdog timeout (no checkins from watchdogd ~91 s)"
  },
  {
    "experiment": "exp11_rho_sweep",
    "cell": "m1_c32768_b6.3",
    "ballast_gib": 6.3,
    "ctx": 32768,
    "models": [
      "router"
    ],
    "target": "router",
    "kv_bits": 16,
    "rho_predicted": 0.839,
    "failure": "kernel_panic_reboot",
    "wired_gib_at_panic": 14.88,
    "panic_type": "watchdog timeout (no checkins from watchdogd 93 s)",
    "evidence": "panic-full-2026-10-06-200329.0002.panic; reboot 2026-10-06 19:32:07, about 4 minutes after the sweep started, during its first cell; no cell data was written",
    "caveat": "Caused by my own safety model: the gate was on demand/capacity (predicted rho 0.84, well inside the survived envelope) but the real invariant is WIRED memory, which the wired ballast itself dominates. A single small model with a 32K context plus 6.3 GiB of wired ballast reaches the same wired level as four models with 16K."
  }
]
```

## Gate 1 aggregate (single target; mean over reps)

|   ballast_gib |   ctx |     ttft |    dec |   decmax |   swap |   n |
|--------------:|------:|---------:|-------:|---------:|-------:|----:|
|             0 |  2048 |  1269.06 | 23.627 |   28.795 |  1.402 |   2 |
|             0 |  8192 |  5984.95 | 29.225 |   33.898 |  0.99  |   2 |
|             0 | 16384 | 14875    | 38.911 |   43.582 |  0.99  |   2 |
|             1 |  2048 |  1255.14 | 22.399 |   24.483 |  0.99  |   2 |
|             1 |  8192 |  5986.35 | 29.644 |   35.819 |  0.99  |   2 |
|             1 | 16384 | 15214.7  | 39.216 |   44.022 |  1.256 |   2 |
|             2 |  2048 |  1257.12 | 22.406 |   24.254 |  1.256 |   2 |
|             2 |  8192 |  5970.77 | 29.727 |   34.881 |  1.248 |   2 |
|             2 | 16384 | 15291.9  | 39.501 |   42.765 |  1.933 |   2 |
|             3 |  2048 |  1254.57 | 22.63  |   26.452 |  1.847 |   2 |
|             3 |  8192 |  6093.52 | 29.552 |   36.013 |  1.84  |   2 |
|             3 | 16384 | 15252.9  | 39.248 |   44.157 |  2.719 |   2 |
|             4 |  2048 |  1248.16 | 22.274 |   24.229 |  1.789 |   2 |
|             4 |  8192 |  5989.73 | 29.638 |   36.888 |  1.782 |   2 |
|             4 | 16384 | 15293.9  | 39.301 |   44.927 |  3.323 |   2 |
|             5 |  2048 |  1257.42 | 22.644 |   24.383 |  1.809 |   2 |
|             5 |  8192 |  6222.89 | 29.975 |   35.334 |  2.558 |   4 |
|             5 | 16384 | 15102.3  | 39.592 |   44.724 |  4.353 |   4 |
|             6 |  2048 |  1262.01 | 22.787 |   24.787 |  2.086 |   2 |
|             6 |  8192 |  6012.51 | 29.936 |   35.146 |  3.207 |   4 |
|             6 | 16384 | 16768.8  | 41.11  |  123.588 |  4.439 |   2 |
|             7 |  2048 |  1259.49 | 22.833 |   26.09  |  2.959 |   2 |
|             7 |  8192 |  6014.78 | 30.152 |   36.07  |  3.847 |   4 |

## Exp 06: KV precision vs memory (isolated)

| model      |   ctx |   bits |   peak_over_weights_gb |   ttft_s |   decode_ms |
|:-----------|------:|-------:|-----------------------:|---------:|------------:|
| extractor  |  2048 |      8 |                  0.773 |    0.335 |       6.833 |
| extractor  |  2048 |     16 |                  0.662 |    0.335 |       7.812 |
| extractor  |  8192 |      8 |                  2.664 |    3.411 |       8.663 |
| extractor  |  8192 |     16 |                  0.801 |    1.531 |      11.44  |
| reasoner   |  2048 |      8 |                  0.875 |    1.337 |      21.229 |
| reasoner   |  2048 |     16 |                  0.875 |    1.335 |      22.082 |
| reasoner   |  8192 |      8 |                  2.97  |   10.656 |      28.482 |
| reasoner   |  8192 |     16 |                  1.617 |    6.436 |      29.694 |
| router     |  2048 |      8 |                  0.841 |    0.205 |       4.527 |
| router     |  2048 |     16 |                  0.84  |    0.211 |       5.105 |
| router     |  8192 |      8 |                  2.273 |    2.91  |       8.028 |
| router     |  8192 |     16 |                  1.469 |    1.234 |      11.665 |
| summarizer |  2048 |      8 |                  0.867 |    0.526 |       9.862 |
| summarizer |  2048 |     16 |                  0.867 |    0.523 |      10.509 |
| summarizer |  8192 |      8 |                  1.791 |    4.134 |      13.155 |
| summarizer |  8192 |     16 |                  1.43  |    2.554 |      17.051 |

## Exp 07: MMLU accuracy under KV precision (paired McNemar vs 16-bit)

| model      |   bits |   acc16 |   acc |   diff |   n |   lost |   gained |   mcnemar_p |
|:-----------|-------:|--------:|------:|-------:|----:|-------:|---------:|------------:|
| router     |      8 |   0.41  | 0.423 |  0.013 | 300 |      5 |        9 |       0.424 |
| router     |      4 |   0.41  | 0.323 | -0.087 | 300 |     60 |       34 |       0.01  |
| extractor  |      8 |   0.427 | 0.423 | -0.003 | 300 |      1 |        0 |       1     |
| extractor  |      4 |   0.427 | 0.403 | -0.023 | 300 |     29 |       22 |       0.401 |
| summarizer |      8 |   0.53  | 0.543 |  0.013 | 300 |      1 |        5 |       0.219 |
| summarizer |      4 |   0.53  | 0.473 | -0.057 | 300 |     43 |       26 |       0.053 |
| reasoner   |      8 |   0.633 | 0.63  | -0.003 | 300 |      4 |        3 |       1     |
| reasoner   |      4 |   0.633 | 0.627 | -0.007 | 300 |     11 |        9 |       0.824 |

## Exp 08: 8-bit KV vs prefill chunk size (peak, steady KV, TTFT, decode)

| model      |   ctx |   bits |   step |   peak_over_weights_gb |   steady_kv_gb |   ttft_s |   decode_ms |
|:-----------|------:|-------:|-------:|-----------------------:|---------------:|---------:|------------:|
| extractor  |  8192 |      8 |    256 |                  0.633 |          0.138 |    3.31  |       8.813 |
| extractor  |  8192 |      8 |    512 |                  0.994 |          0.138 |    3.28  |       8.801 |
| extractor  |  8192 |      8 |   1024 |                  1.838 |          0.138 |    3.215 |       8.807 |
| extractor  |  8192 |      8 |   2048 |                  2.664 |          0.138 |    3.374 |       8.931 |
| extractor  |  8192 |     16 |    256 |                  0.636 |          0.258 |    1.792 |      11.672 |
| extractor  |  8192 |     16 |    512 |                  0.784 |          0.258 |    1.691 |      11.669 |
| extractor  |  8192 |     16 |   1024 |                  0.749 |          0.258 |    1.49  |      11.669 |
| extractor  |  8192 |     16 |   2048 |                  0.801 |          0.258 |    1.461 |      11.646 |
| reasoner   |  8192 |      8 |    256 |                  1.074 |          0.617 |   10.324 |      29.373 |
| reasoner   |  8192 |      8 |    512 |                  1.509 |          0.617 |    9.605 |      29.093 |
| reasoner   |  8192 |      8 |   1024 |                  2.343 |          0.617 |    9.9   |      29.067 |
| reasoner   |  8192 |      8 |   2048 |                  2.97  |          0.617 |   10.748 |      29.045 |
| reasoner   |  8192 |     16 |    256 |                  1.544 |          1.16  |    7.716 |      31.08  |
| reasoner   |  8192 |     16 |    512 |                  1.558 |          1.16  |    6.59  |      29.78  |
| reasoner   |  8192 |     16 |   1024 |                  1.665 |          1.16  |    6.425 |      29.805 |
| reasoner   |  8192 |     16 |   2048 |                  1.617 |          1.16  |    6.44  |      29.846 |
| reasoner   | 16384 |      8 |    256 |                  2.093 |          1.215 |   29.88  |      39.546 |
| reasoner   | 16384 |      8 |    512 |                  2.909 |          1.215 |   28.409 |      39.539 |
| reasoner   | 16384 |      8 |   1024 |                  4.223 |          1.215 |   28.938 |      39.559 |
| reasoner   | 16384 |      8 |   2048 |                  5.547 |          1.215 |   30.395 |      39.828 |
| reasoner   | 16384 |     16 |    256 |                  2.669 |          2.285 |   18.29  |      39.463 |
| reasoner   | 16384 |     16 |    512 |                  2.669 |          2.285 |   15.994 |      39.47  |
| reasoner   | 16384 |     16 |   1024 |                  2.697 |          2.285 |   15.546 |      39.703 |
| reasoner   | 16384 |     16 |   2048 |                  2.688 |          2.285 |   15.694 |      39.4   |
| router     |  8192 |      8 |    256 |                  1.006 |          0.481 |    3.461 |       8.215 |
| router     |  8192 |      8 |    512 |                  0.94  |          0.481 |    2.652 |       8.237 |
| router     |  8192 |      8 |   1024 |                  1.374 |          0.481 |    2.723 |       8.209 |
| router     |  8192 |      8 |   2048 |                  2.273 |          0.481 |    2.982 |       8.244 |
| router     |  8192 |     16 |    256 |                  1.366 |          0.903 |    2.533 |      11.989 |
| router     |  8192 |     16 |    512 |                  1.426 |          0.903 |    1.425 |      11.827 |
| router     |  8192 |     16 |   1024 |                  1.391 |          0.903 |    1.305 |      11.729 |
| router     |  8192 |     16 |   2048 |                  1.469 |          0.903 |    1.245 |      11.699 |
| summarizer |  8192 |      8 |    256 |                  1.035 |          0.48  |    4.451 |      14.644 |
| summarizer |  8192 |      8 |    512 |                  0.96  |          0.48  |    3.98  |      13.536 |
| summarizer |  8192 |      8 |   1024 |                  1.424 |          0.48  |    4.132 |      15.951 |
| summarizer |  8192 |      8 |   2048 |                  1.791 |          0.48  |    4.165 |      15.693 |
| summarizer |  8192 |     16 |    256 |                  1.36  |          0.902 |    3.458 |      16.995 |
| summarizer |  8192 |     16 |    512 |                  1.326 |          0.902 |    2.68  |      17.008 |
| summarizer |  8192 |     16 |   1024 |                  1.373 |          0.902 |    2.541 |      17.012 |
| summarizer |  8192 |     16 |   2048 |                  1.43  |          0.902 |    2.476 |      17.073 |

## Recipe quality: dNLL of 8-bit KV at prefill chunk 256 (8K ctx, 20 windows)

| model      |   n |   dnll |     lo |    hi | passes   |
|:-----------|----:|-------:|-------:|------:|:---------|
| extractor  |  20 |  0     | -0.001 | 0.002 | True     |
| reasoner   |  20 |  0.004 | -0.001 | 0.009 | True     |
| router     |  20 |  0.009 | -0.007 | 0.026 | True     |
| summarizer |  20 |  0.02  |  0.007 | 0.032 | True     |

## Recipe quality: MMLU, 8-bit KV at prefill chunk 256

| model      |   bits |   step |   acc16 |   acc |   diff |   n |   lost |   gained |   mcnemar_p |
|:-----------|-------:|-------:|--------:|------:|-------:|----:|-------:|---------:|------------:|
| router     |      8 |    256 |   0.41  | 0.43  |  0.02  | 300 |     14 |       20 |       0.392 |
| extractor  |      8 |    256 |   0.423 | 0.423 |  0     | 300 |      1 |        1 |       1     |
| summarizer |      8 |    256 |   0.53  | 0.54  |  0.01  | 300 |      9 |       12 |       0.664 |
| reasoner   |      8 |    256 |   0.637 | 0.633 | -0.003 | 300 |      3 |        2 |       1     |

## Sensitivity of held-out conclusions to the SLO definition

|   k |   floor_mult |   unmanaged |   pressure_aware_tuned_diff |   pressure_aware_tuned_p |   load_on_demand_diff |   load_on_demand_p |   edf_cap2_diff |   edf_cap2_p |   fixedkv8_diff |   fixedkv8_p |   best_baseline |   controller | gate2_win   |
|----:|-------------:|------------:|----------------------------:|-------------------------:|----------------------:|-------------------:|----------------:|-------------:|----------------:|-------------:|----------------:|-------------:|:------------|
|   2 |          0.5 |       0.491 |                      -0.045 |                    0.008 |                -0.046 |              0.322 |          -0.117 |        0.002 |           0.005 |        0.742 |           0.53  |        0.446 | False       |
|   2 |          1   |       0.687 |                      -0.14  |                    0.002 |                -0.111 |              0.004 |          -0.245 |        0.004 |           0.003 |        0.844 |           0.698 |        0.547 | False       |
|   2 |          2   |       0.795 |                      -0.132 |                    0.002 |                -0.122 |              0.004 |          -0.273 |        0.004 |           0.009 |        0.125 |           0.804 |        0.663 | False       |
|   3 |          0.5 |       0.596 |                      -0.1   |                    0.004 |                -0.108 |              0.014 |          -0.203 |        0.002 |           0.016 |        0.148 |           0.632 |        0.496 | False       |
|   3 |          1   |       0.687 |                      -0.14  |                    0.002 |                -0.111 |              0.004 |          -0.245 |        0.004 |           0.006 |        0.641 |           0.698 |        0.547 | False       |
|   3 |          2   |       0.795 |                      -0.132 |                    0.002 |                -0.122 |              0.004 |          -0.273 |        0.004 |           0.009 |        0.125 |           0.804 |        0.663 | False       |
|   5 |          0.5 |       0.67  |                      -0.13  |                    0.002 |                -0.156 |              0.002 |          -0.254 |        0.002 |           0.01  |        0.438 |           0.68  |        0.54  | False       |
|   5 |          1   |       0.703 |                      -0.133 |                    0.002 |                -0.121 |              0.004 |          -0.257 |        0.004 |           0.006 |        0.641 |           0.709 |        0.57  | False       |
|   5 |          2   |       0.795 |                      -0.132 |                    0.002 |                -0.122 |              0.004 |          -0.273 |        0.004 |           0.009 |        0.125 |           0.804 |        0.663 | False       |

## SIMULATION (crash modelled): sim_explore_conv_r0.45_pooled.csv

| policy               |   slo |   worst |   crash |   p95_ms |
|:---------------------|------:|--------:|--------:|---------:|
| unmanaged            | 0.9   |   0.109 |   0.075 |  4497.68 |
| pressure_aware_tuned | 0.877 |   0.109 |   0.008 |  3751.25 |
| fixedkv8             | 0.855 |   0.281 |   0.05  |  6929.72 |
| edf_cap2             | 0.841 |   0.61  |   0     |  5172.43 |
| pa_wired             | 0.832 |   0.109 |   0.008 |  3937.2  |
| pa_wired_14          | 0.785 |   0.293 |   0     |  4295.15 |

## SIMULATION (crash modelled): sim_heldout_code_r0.45_pooled.csv

| policy               |   slo |   worst |   crash |   p95_ms |
|:---------------------|------:|--------:|--------:|---------:|
| static_partition     | 0.357 |       0 |   0.15  |  29567.9 |
| window4096           | 0.352 |       0 |   0.158 |  29642.1 |
| unmanaged            | 0.343 |       0 |   0.217 |  25323.3 |
| edf_cap2             | 0.335 |       0 |   0.05  |  38920.7 |
| fixedkv8             | 0.33  |       0 |   0.092 |  45725.2 |
| pressure_aware_tuned | 0.326 |       0 |   0.033 |  13019.5 |
| pressure_aware       | 0.306 |       0 |   0     |  13813.6 |
| load_on_demand       | 0.296 |       0 |   0     |  58416.8 |

## SIMULATION (crash modelled): sim_heldout_conv_r0.45_pooled.csv

| policy               |   slo |   worst |   crash |   p95_ms |
|:---------------------|------:|--------:|--------:|---------:|
| static_partition     | 0.874 |   0.086 |   0.05  |  4874.66 |
| unmanaged            | 0.874 |   0.086 |   0.05  |  4874.66 |
| window4096           | 0.874 |   0.086 |   0.05  |  4874.66 |
| pressure_aware_tuned | 0.866 |   0.544 |   0     |  5311.32 |
| fixedkv8             | 0.838 |   0.086 |   0.058 |  7439.05 |
| edf_cap2             | 0.805 |   0.509 |   0     |  5886.13 |
| pressure_aware       | 0.778 |   0.175 |   0     |  6389.77 |
| load_on_demand       | 0.677 |   0.493 |   0     | 13147.2  |

## SIMULATION (crash modelled): sim_tune_final_pooled.csv

| policy               |   slo |   worst |   crash |   p95_ms |
|:---------------------|------:|--------:|--------:|---------:|
| pressure_aware_tuned | 0.896 |   0.754 |   0     |  2275.12 |
| fixedkv8             | 0.883 |   0.165 |   0.022 |  4300.36 |
| edf_cap2             | 0.875 |   0.754 |   0     |  2356.47 |
| static_partition     | 0.867 |   0.012 |   0.067 |  2289.29 |
| unmanaged            | 0.867 |   0.012 |   0.067 |  2289.29 |
| window4096           | 0.867 |   0.012 |   0.067 |  2289.29 |
| pressure_aware       | 0.835 |   0.596 |   0     |  3108.88 |
| load_on_demand       | 0.727 |   0.632 |   0     |  6892.2  |

## Collateral-damage table: results/raw/exp03_explore_b4/victim_pareto.csv

|   ballast |   load | policy               |   n |   slo |   v_cold |   v_hot |   v_gt5 |   swapouts |      p95 |
|----------:|-------:|:---------------------|----:|------:|---------:|--------:|--------:|-----------:|---------:|
|         4 |      1 | lod_2.4              |   5 | 0.569 |    0.068 |   0.178 |   0     |     1161.6 | 14760    |
|         4 |      1 | lod_2.8              |   5 | 0.633 |    0.804 |   0.213 |   0     |    15606.6 | 12606.7  |
|         4 |      1 | lod_3.2              |   5 | 0.663 |    0.442 |   0.428 |   0     |    47539   |  9530.03 |
|         4 |      1 | lod_3.6              |   5 | 0.742 |    0.486 |   0.303 |   0     |    11854.4 |  8472.61 |
|         4 |      1 | pa_wired             |   5 | 0.621 |    5.439 |   1.412 |   0.003 |   126831   |  4430.78 |
|         4 |      1 | pa_wired_14          |   5 | 0.775 |    3.277 |   0.962 |   0.002 |   114604   |  5204.3  |
|         4 |      1 | pressure_aware_tuned |   5 | 0.772 |    3.032 |   0.053 |   0.001 |    50618.2 |  5059.82 |
|         4 |      1 | unmanaged            |   5 | 0.817 |    3.195 |   0.052 |   0.001 |    69666.4 |  6090.18 |

## Collateral-damage table: results/raw/exp03_heldout_hw/victim_pareto.csv

|   ballast |   load | policy               |   n |   slo |   v_cold |   v_hot |   v_gt5 |   swapouts |      p95 |
|----------:|-------:|:---------------------|----:|------:|---------:|--------:|--------:|-----------:|---------:|
|         4 |    1   | edf_cap2             |   5 | 0.62  |    3.817 |   0.097 |   0.002 |    51182.4 | 10787.2  |
|         4 |    1   | fixedkv8             |   5 | 0.831 |    2.156 |   0.099 |   0     |    42561.6 | 11347.9  |
|         4 |    1   | load_on_demand       |   5 | 0.654 |    0.052 |   0.038 |   0     |        0   | 22730.6  |
|         4 |    1   | pressure_aware       |   5 | 0.682 |    3.339 |   0.422 |   0.001 |    60487   | 11102.3  |
|         4 |    1   | pressure_aware_tuned |   5 | 0.71  |    3.768 |   0.097 |   0     |    57701.6 |  9965.84 |
|         4 |    1   | static_partition     |   5 | 0.811 |    4.053 |   0.391 |   0.001 |    69581.6 | 11549.9  |
|         4 |    1   | unmanaged            |   5 | 0.811 |    3.323 |   0.149 |   0.001 |    67799.2 | 11875.4  |
|         4 |    1   | window4096           |   5 | 0.811 |    3.491 |   0.23  |   0.002 |    50423.2 | 11596.9  |
|         4 |    1.5 | edf_cap2             |   5 | 0.264 |    2.686 |   0.035 |   0.001 |    23416   | 23218.7  |
|         4 |    1.5 | fixedkv8             |   5 | 0.555 |    2.088 |   0.096 |   0     |    30791.2 | 23303.8  |
|         4 |    1.5 | load_on_demand       |   5 | 0.498 |    0.034 |   0.017 |   0     |        0   | 36906.8  |
|         4 |    1.5 | pressure_aware       |   5 | 0.354 |    2.459 |   0.083 |   0.001 |    27615.8 | 16551.9  |
|         4 |    1.5 | pressure_aware_tuned |   5 | 0.385 |    3.062 |   0.089 |   0.001 |    39666.4 | 15966.5  |
|         4 |    1.5 | static_partition     |   5 | 0.561 |    3.46  |   0.035 |   0.001 |    33490.2 | 24485.5  |
|         4 |    1.5 | unmanaged            |   5 | 0.564 |    3.953 |   0.043 |   0.001 |    38367.8 | 24471    |
|         4 |    1.5 | window4096           |   5 | 0.565 |    3.142 |   0.031 |   0.001 |    36518.4 | 24511.1  |

## Collateral-damage table: results/raw/exp03_heldout_hw_merged/victim_pareto.csv

|   ballast |   load | policy               |   n |   slo |   v_cold |   v_hot |   v_gt5 |   swapouts |      p95 |
|----------:|-------:|:---------------------|----:|------:|---------:|--------:|--------:|-----------:|---------:|
|         4 |    1   | edf_cap2             |   5 | 0.62  |    3.817 |   0.097 |   0.002 |    51182.4 | 10787.2  |
|         4 |    1   | fixedkv8             |   5 | 0.831 |    2.156 |   0.099 |   0     |    42561.6 | 11347.9  |
|         4 |    1   | load_on_demand       |   5 | 0.654 |    0.052 |   0.038 |   0     |        0   | 22730.6  |
|         4 |    1   | pressure_aware       |   5 | 0.682 |    3.339 |   0.422 |   0.001 |    60487   | 11102.3  |
|         4 |    1   | pressure_aware_tuned |   5 | 0.71  |    3.768 |   0.097 |   0     |    57701.6 |  9965.84 |
|         4 |    1   | static_partition     |   5 | 0.822 |    4.3   |   0.101 |   0.002 |    83772.8 | 10823.5  |
|         4 |    1   | unmanaged            |   5 | 0.811 |    3.323 |   0.149 |   0.001 |    67799.2 | 11875.4  |
|         4 |    1   | window4096           |   5 | 0.827 |    4.124 |   0.3   |   0.001 |    85756   | 10944.9  |
|         4 |    1.5 | edf_cap2             |   5 | 0.264 |    2.686 |   0.035 |   0.001 |    23416   | 23218.7  |
|         4 |    1.5 | fixedkv8             |   5 | 0.555 |    2.088 |   0.096 |   0     |    30791.2 | 23303.8  |
|         4 |    1.5 | load_on_demand       |   5 | 0.498 |    0.034 |   0.017 |   0     |        0   | 36906.8  |
|         4 |    1.5 | pressure_aware       |   5 | 0.354 |    2.459 |   0.083 |   0.001 |    27615.8 | 16551.9  |
|         4 |    1.5 | pressure_aware_tuned |   5 | 0.385 |    3.062 |   0.089 |   0.001 |    39666.4 | 15966.5  |
|         4 |    1.5 | static_partition     |   5 | 0.546 |    4.048 |   0.44  |   0.002 |   110346   | 26182.5  |
|         4 |    1.5 | unmanaged            |   5 | 0.564 |    3.953 |   0.043 |   0.001 |    38367.8 | 24471    |
|         4 |    1.5 | window4096           |   5 | 0.569 |    3.848 |   0.702 |   0.001 |   108710   | 25653.9  |

## Figures

- results/fig_footprint_predictor.png
- results/fig_gate1.png
- results/raw/exp03_explore_b4/fig_budget_sweep.png
- results/raw/exp03_explore_b4/fig_pareto.png
- results/raw/exp03_explore_b4/fig_timeline.png
- results/raw/exp03_explore_b4/fig_victim_pareto_b4_l1.png
- results/raw/exp03_heldout_hw/fig_budget_sweep.png
- results/raw/exp03_heldout_hw/fig_pareto.png
- results/raw/exp03_heldout_hw/fig_timeline.png
- results/raw/exp03_heldout_hw/fig_victim_pareto_b4_l1.5.png
- results/raw/exp03_heldout_hw/fig_victim_pareto_b4_l1.png
- results/raw/exp03_heldout_hw_merged/fig_budget_sweep.png
- results/raw/exp03_heldout_hw_merged/fig_pareto.png
- results/raw/exp03_heldout_hw_merged/fig_victim_pareto_b4_l1.5.png
- results/raw/exp03_heldout_hw_merged/fig_victim_pareto_b4_l1.png
- results/raw/exp03_smoke2_1791137759/fig_budget_sweep.png
- results/raw/exp03_smoke2_1791137759/fig_pareto.png
- results/raw/exp03_smoke2_1791137759/fig_timeline.png
- results/raw/exp03_studyB_heldout/fig_studyB.png
- results/sim_explore_conv_r0.45_fig.png
- results/sim_heldout_code_r0.45_fig.png
- results/sim_heldout_conv_r0.45_fig.png
- results/sim_tune_final_fig.png
