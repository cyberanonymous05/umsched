"""Memory ballast: shrinks usable RAM to emulate a smaller unified-memory device.

Two modes. `wired=True` (default) mlock()s the pages, so the OS can neither compress nor swap them: a hard, reproducible
reduction of RAM, but harsher than a physically smaller machine. `wired=False` leaves the pages ordinary and compressible,
which is closer to a real device's competing workload but gives the OS a way out. Comparing the two is a validity check
on the emulation itself (see experiments/exp10_ballast_mode.py).

A child process mmaps `nbytes`, touches every page and mlock()s it. Wired pages cannot be
compressed or swapped, so the rest of the system sees exactly `nbytes` less RAM. The child
exits (releasing the memory) when the parent dies, on SIGTERM, or on stdin EOF.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import mmap
import os
import signal
import subprocess
import sys
import time

GIB = 1 << 30
HARD_CAP_GIB = 9.0  # refuse to wire more than this on a 16 GiB machine


def _child(nbytes: int, ppid: int, wired: bool = True, incompressible: bool = False) -> None:
    libc = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
    libc.mlock.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    signal.signal(signal.SIGTERM, lambda *_: os._exit(0))
    buf = mmap.mmap(-1, nbytes)
    page = mmap.PAGESIZE
    if incompressible:                          # random bytes: the OS compressor cannot shrink them, so non-wired pages must be swapped to relieve pressure
        block = os.urandom(1 << 24)
        for off in range(0, nbytes, len(block)):
            n = min(len(block), nbytes - off)
            buf[off:off + n] = block[:n]
    else:
        for off in range(0, nbytes, page):
            buf[off] = 1
    if wired:
        addr = ctypes.addressof(ctypes.c_char.from_buffer(buf))
        rc = libc.mlock(ctypes.c_void_p(addr), ctypes.c_size_t(nbytes))
        if rc != 0:
            print(f"ERR mlock errno={ctypes.get_errno()}", flush=True)
            os._exit(2)
    print("READY", flush=True)
    while os.getppid() == ppid:
        time.sleep(0.5)
    os._exit(0)


class Ballast:
    def __init__(self, nbytes: int, hard_cap_gib: float = HARD_CAP_GIB, wired: bool = True, incompressible: bool = False):
        if nbytes > hard_cap_gib * GIB:
            raise ValueError(f"ballast {nbytes / GIB:.1f} GiB exceeds hard cap {hard_cap_gib} GiB")
        self.nbytes = int(nbytes)
        self.wired = wired
        self.incompressible = incompressible
        self.proc: subprocess.Popen | None = None

    def __enter__(self) -> "Ballast":
        if self.nbytes <= 0:
            return self
        self.proc = subprocess.Popen(
            [sys.executable, "-m", "umsched.ballast", str(self.nbytes), str(os.getpid()), "1" if self.wired else ("2" if self.incompressible else "0")],
            stdout=subprocess.PIPE, text=True,
        )
        line = self.proc.stdout.readline().strip()
        if line != "READY":
            self.close()
            raise RuntimeError(f"ballast failed: {line!r}")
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
    _child(int(sys.argv[1]), int(sys.argv[2]), wired=(len(sys.argv) < 4 or sys.argv[3] == "1"), incompressible=(len(sys.argv) >= 4 and sys.argv[3] == "2"))
