"""Synthetic foreground 'victim' app: measures how much a co-running workload stalls OTHER apps.

Holds a hot set (touched often) and a cold set (touched rarely, like a background tab or editor).
Pages are ~2.7x compressible (6 KiB random + 10 KiB zeros per 16 KiB page), like typical app memory.
Every access is timed; a page that the OS compressed or swapped shows up as a multi-millisecond stall.
Writes one CSV row per second. Exits when the parent dies.
"""
from __future__ import annotations

import csv
import mmap
import os
import subprocess
import sys
import time

import numpy as np

PAGE = 16384
GIB = 1 << 30


def _child(hot_mib: int, cold_gib: float, out: str, ppid: int, hot_hz: float = 200.0, cold_hz: float = 20.0) -> None:
    rng = np.random.default_rng(0)

    def make(nbytes: int):
        buf = mmap.mmap(-1, nbytes)
        arr = np.frombuffer(buf, dtype=np.uint8)
        pages = nbytes // PAGE
        step = 4096                                           # pages per chunk (64 MiB)
        for s in range(0, pages, step):
            n = min(step, pages - s)
            blk = np.zeros((n, PAGE), dtype=np.uint8)
            blk[:, :6144] = rng.integers(0, 256, size=(n, 6144), dtype=np.uint8)
            arr[s * PAGE:(s + n) * PAGE] = blk.reshape(-1)
        return buf, arr, pages

    hot_b, hot, hot_pages = make(hot_mib * (1 << 20))
    cold_b, cold, cold_pages = make(int(cold_gib * GIB))
    print("READY", flush=True)
    f = open(out, "w", newline="")
    w = csv.writer(f)
    w.writerow(["t", "n_hot", "hot_p50_us", "hot_p99_us", "hot_max_us", "n_cold", "cold_p50_us", "cold_p99_us",
                "cold_max_us", "cold_gt5ms"])
    t0 = time.monotonic()
    next_hot = next_cold = time.perf_counter()
    win_end = time.monotonic() + 1.0
    hl, cl = [], []
    ph, pc = 1.0 / hot_hz, 1.0 / cold_hz
    while os.getppid() == ppid:
        now = time.perf_counter()
        did = False
        if now >= next_hot:
            i = int(rng.integers(0, hot_pages)) * PAGE + int(rng.integers(0, PAGE))
            a = time.perf_counter_ns(); hot[i] ^= 1; hl.append((time.perf_counter_ns() - a) / 1e3)
            next_hot += ph; did = True
        if now >= next_cold:
            i = int(rng.integers(0, cold_pages)) * PAGE + int(rng.integers(0, PAGE))
            a = time.perf_counter_ns(); cold[i] ^= 1; cl.append((time.perf_counter_ns() - a) / 1e3)
            next_cold += pc; did = True
        if time.monotonic() >= win_end:
            def q(x, p):
                return float(np.percentile(x, p)) if x else float("nan")
            w.writerow([round(time.monotonic() - t0, 2), len(hl), q(hl, 50), q(hl, 99), max(hl or [float("nan")]),
                        len(cl), q(cl, 50), q(cl, 99), max(cl or [float("nan")]), sum(x > 5000 for x in cl)])
            f.flush(); hl, cl = [], []; win_end += 1.0
        if not did:
            time.sleep(0.0005)
    f.close()


class Victim:
    def __init__(self, out_csv: str, hot_mib: int = 64, cold_gib: float = 2.0):
        self.out, self.hot_mib, self.cold_gib = out_csv, hot_mib, cold_gib
        self.proc: subprocess.Popen | None = None

    def __enter__(self) -> "Victim":
        if self.cold_gib <= 0:
            return self
        self.proc = subprocess.Popen([sys.executable, "-m", "umsched.victim", str(self.hot_mib), str(self.cold_gib),
                                      self.out, str(os.getpid())], stdout=subprocess.PIPE, text=True)
        if self.proc.stdout.readline().strip() != "READY":
            self.close()
            raise RuntimeError("victim failed to start")
        return self

    def close(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None

    def __exit__(self, *exc) -> None:
        self.close()


if __name__ == "__main__":
    _child(int(sys.argv[1]), float(sys.argv[2]), sys.argv[3], int(sys.argv[4]))
