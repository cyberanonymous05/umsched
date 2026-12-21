"""Tests for the analyses added with Amendments 14-15 (exact paired interval; llama.cpp log parsing; wired windows)."""
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "analysis"))
sys.path.insert(0, os.path.join(ROOT, "experiments"))
sys.path.insert(0, ROOT)


def test_tango_interval_brackets_difference():
    from kv_noninferiority import paired_counts, tango_interval
    a = np.array([1] * 200 + [0] * 100)
    b = a.copy()
    b[:5] = 0          # five questions lost
    b[200:209] = 1     # nine gained
    n01, n10, n = paired_counts(a, b)
    assert (n01, n10, n) == (5, 9, 300)
    diff, lo, hi = tango_interval(n01, n10, n)
    assert abs(diff - 4 / 300) < 1e-12
    assert lo < diff < hi
    assert lo > -0.02 and hi < 0.05


def test_tango_interval_without_discordance_has_nonzero_width():
    """The conditional Clopper-Pearson mapping used before gave zero width when no answer changed; Tango does not."""
    from kv_noninferiority import paired_counts, tango_interval
    a = np.array([1, 0, 1, 1, 0] * 60)
    n01, n10, n = paired_counts(a, a.copy())
    diff, lo, hi = tango_interval(n01, n10, n)
    assert diff == 0 and lo < 0 < hi


def test_llamacpp_buffer_parser_reads_runtime_log_lines():
    from exp13_llamacpp_crosscheck import parse_buffers
    log = """0.00.249.458 I load_tensors:   CPU_Mapped model buffer size =   157.65 MiB
0.00.249.458 I load_tensors:  MTL0_Mapped model buffer size =   604.15 MiB
0.00.269.577 I llama_kv_cache:       MTL0 KV buffer size =   924.00 MiB
0.00.324.443 I sched_reserve:       MTL0 compute buffer size =  1210.04 MiB
0.00.324.446 I sched_reserve:        CPU compute buffer size =   114.05 MiB"""
    b = parse_buffers(log)
    assert b["model_MTL0_mib"] == 604.15 and b["model_CPU_mib"] == 157.65
    assert b["kv_MTL0_mib"] == 924.0
    assert b["compute_MTL0_mib"] == 1210.04 and b["compute_CPU_mib"] == 114.05


def test_wired_window_selects_samples_inside_interval():
    from exp12_wired_accounting import window
    samples = [(0.0, 1), (1.0, 2), (2.0, 3), (3.0, 4)]
    assert window(samples, 0.5, 2.5) == [2, 3]
