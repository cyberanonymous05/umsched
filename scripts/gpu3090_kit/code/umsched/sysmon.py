"""Host memory / thermal telemetry for macOS (no sudo required)."""
from __future__ import annotations

import ctypes
import ctypes.util
import os
import re
import subprocess
import threading
import time
from dataclasses import dataclass, field, asdict

import psutil

PAGE = 16384  # Apple Silicon page size; overwritten from vm_stat header at import
_VM_KEYS = {
    "Pages free": "free",
    "Pages active": "active",
    "Pages inactive": "inactive",
    "Pages speculative": "speculative",
    "Pages wired down": "wired",
    "Pages purgeable": "purgeable",
    "Pages stored in compressor": "comp_stored",
    "Pages occupied by compressor": "comp_occupied",
    "Decompressions": "decompressions",
    "Compressions": "compressions",
    "Pageins": "pageins",
    "Pageouts": "pageouts",
    "Swapins": "swapins",
    "Swapouts": "swapouts",
}


def _run(cmd: list[str]) -> str:
    return subprocess.run(cmd, capture_output=True, text=True, timeout=5).stdout


def vm_stat() -> dict[str, int]:
    """Parse `vm_stat`. Page counts are converted to bytes; event counters stay raw."""
    global PAGE
    out = _run(["vm_stat"])
    m = re.search(r"page size of (\d+) bytes", out)
    if m:
        PAGE = int(m.group(1))
    res: dict[str, int] = {}
    for line in out.splitlines():
        if ":" not in line:
            continue
        k, v = line.split(":", 1)
        k = k.strip().strip('"')
        if k in _VM_KEYS:
            n = int(v.strip().rstrip("."))
            name = _VM_KEYS[k]
            res[name] = n * PAGE if name in {
                "free", "active", "inactive", "speculative", "wired",
                "purgeable", "comp_stored", "comp_occupied"} else n
    return res


_LIBC = None
_MACH = None


def wired_bytes_fast() -> int:
    """System wired memory through the Mach host_statistics64 call (no subprocess, so it cannot stall under heavy wired pressure).
    Returns -1 if the call fails. Used by the wired guard; vm_stat() remains the reference reader for results."""
    global _MACH
    import ctypes
    try:
        if _MACH is None:
            _MACH = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
            _MACH.mach_host_self.restype = ctypes.c_uint32
            _MACH.host_statistics64.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_void_p, ctypes.POINTER(ctypes.c_uint32)]
            _MACH.host_statistics64.restype = ctypes.c_int
        buf = (ctypes.c_uint32 * 64)()
        cnt = ctypes.c_uint32(64)
        if _MACH.host_statistics64(_MACH.mach_host_self(), 4, buf, ctypes.byref(cnt)) != 0:   # HOST_VM_INFO64
            return -1
        page = os.sysconf("SC_PAGE_SIZE")
        return int(buf[3]) * page                                                              # wire_count is the 4th natural_t
    except Exception:
        return -1


def pressure_level() -> int:
    """kern.memorystatus_vm_pressure_level: 1 normal, 2 warn, 4 critical.

    Read through libc sysctlbyname rather than the sysctl(8) binary: under heavy wired-memory pressure spawning a
    process can stall for many seconds, and a monitoring thread that blocks there stops guarding the run (see
    results/findings_log.md F40, where exactly this killed the sampler during a cell that then panicked the machine).
    """
    global _LIBC
    try:
        if _LIBC is None:
            # ctypes.util is imported at module level: a function-local import would make `ctypes` a local name and
            # every call after the first would fail and return -1 (Amendment 49).
            _LIBC = ctypes.CDLL(ctypes.util.find_library("c"), use_errno=True)
        val = ctypes.c_int(0)
        size = ctypes.c_size_t(ctypes.sizeof(val))
        if _LIBC.sysctlbyname(b"kern.memorystatus_vm_pressure_level", ctypes.byref(val), ctypes.byref(size), None, 0) != 0:
            return -1
        return int(val.value)
    except Exception:
        return -1


def swap_used_bytes() -> int:
    return int(psutil.swap_memory().used)


def available_bytes() -> int:
    """psutil 'available' = free + inactive + speculative(+purgeable) on macOS."""
    return int(psutil.virtual_memory().available)

_libsys = ctypes.CDLL("/usr/lib/libSystem.dylib")


def notify_state(name: str = "com.apple.system.thermalpressurelevel") -> int:
    """64-bit state of a Darwin notification (no sudo, no subprocess); -1 if unavailable.
    For the default name: macOS thermal pressure level, 0 nominal, 1 moderate, 2 heavy, 3 trapping, 4 sleeping."""
    tok, st = ctypes.c_int(0), ctypes.c_uint64(0)
    if _libsys.notify_register_check(name.encode(), ctypes.byref(tok)) != 0:
        return -1
    try:
        return int(st.value) if _libsys.notify_get_state(tok, ctypes.byref(st)) == 0 else -1
    finally:
        _libsys.notify_cancel(tok)


def ns_thermal_state() -> int:
    """NSProcessInfo.thermalState (0 nominal, 1 fair, 2 serious, 3 critical), a second source next to notify_state(); -1 if unavailable."""
    try:
        objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib"); ctypes.CDLL("/System/Library/Frameworks/Foundation.framework/Foundation")
        objc.objc_getClass.restype = ctypes.c_void_p; objc.objc_getClass.argtypes = [ctypes.c_char_p]
        objc.sel_registerName.restype = ctypes.c_void_p; objc.sel_registerName.argtypes = [ctypes.c_char_p]
        send = ctypes.CFUNCTYPE(ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
        send_i = ctypes.CFUNCTYPE(ctypes.c_long, ctypes.c_void_p, ctypes.c_void_p)(("objc_msgSend", objc))
        info = send(objc.objc_getClass(b"NSProcessInfo"), objc.sel_registerName(b"processInfo"))
        return int(send_i(info, objc.sel_registerName(b"thermalState")))
    except Exception:
        return -1


def power_state() -> dict:
    """Live power source, battery percentage and low-power mode (pmset, no sudo)."""
    b, g = _run(["pmset", "-g", "batt"]), _run(["pmset", "-g"])
    src = re.search(r"drawing from '([^']+)'", b); pct = re.search(r"(\d+)%", b); lp = re.search(r"lowpowermode\s+(\d)", g)
    return dict(source=src.group(1) if src else "?", battery_pct=int(pct.group(1)) if pct else -1, lowpowermode=int(lp.group(1)) if lp else -1)


def os_build() -> dict:
    """Live macOS version and build. Read at run time: results/device_info.json is a static file and went stale when the OS was updated."""
    return dict(macos=_run(["sw_vers", "-productVersion"]).strip(), build=_run(["sw_vers", "-buildVersion"]).strip())


def thermal_state() -> str:
    """DEPRECATED, uninformative on Apple silicon: it looks for Intel-only pmset limits and so always returns 'nominal' here.
    Kept only so old metadata stays readable; use notify_state() (Amendment 44)."""
    out = _run(["pmset", "-g", "therm"])
    if "CPU_Speed_Limit" in out or "Scheduler_Limit" in out:
        lim = re.findall(r"(CPU_\w+)\s*=\s*(\d+)", out)
        if any(int(v) < 100 for _, v in lim):
            return "throttled:" + ",".join(f"{k}={v}" for k, v in lim)
    return "nominal"


@dataclass
class Sample:
    t: float
    avail: int
    swap_used: int
    pressure: int
    free: int
    inactive: int
    wired: int
    comp_occupied: int
    comp_stored: int
    pageins: int
    pageouts: int
    swapins: int
    swapouts: int
    compressions: int
    decompressions: int


def take_sample() -> Sample:
    v = vm_stat()
    return Sample(
        t=time.monotonic(), avail=available_bytes(), swap_used=swap_used_bytes(),
        pressure=pressure_level(), free=v.get("free", 0), inactive=v.get("inactive", 0),
        wired=v.get("wired", 0), comp_occupied=v.get("comp_occupied", 0),
        comp_stored=v.get("comp_stored", 0), pageins=v.get("pageins", 0),
        pageouts=v.get("pageouts", 0), swapins=v.get("swapins", 0),
        swapouts=v.get("swapouts", 0), compressions=v.get("compressions", 0),
        decompressions=v.get("decompressions", 0),
    )


@dataclass
class Sampler:
    """Background thread sampling host memory at `hz`. Also enforces safety limits."""
    hz: float = 4.0
    swap_cap_bytes: int = 4 << 30
    critical_grace_s: float = 3.0
    avail_floor_bytes: int = int(0.25 * (1 << 30))
    floor_grace_s: float = 2.0
    stall_abort_s: float = 20.0
    pressure_unreadable_abort_s: float = 5.0   # fail closed: a guard that cannot read the pressure level stops the run
    wired_abort_bytes: int = 0          # >0: a 10 Hz guard thread kills every child process (workers, ballast) when system wired memory exceeds this
    sample_errors: int = 0
    _last_ok: float = field(default_factory=time.monotonic)
    samples: list[Sample] = field(default_factory=list)
    abort: threading.Event = field(default_factory=threading.Event)
    abort_reason: str = ""
    _stop: threading.Event = field(default_factory=threading.Event)
    _thr: threading.Thread | None = None

    def start(self) -> "Sampler":
        self._thr = threading.Thread(target=self._loop, daemon=True)
        self._thr.start()
        if self.wired_abort_bytes > 0:
            self._guard_thr = threading.Thread(target=self._wired_guard, daemon=True)
            self._guard_thr.start()
        return self

    def _wired_guard(self) -> None:
        """Independent of take_sample(): never spawns a process, so it keeps guarding when vm_stat/sysctl would stall.
        On breach it sets abort and SIGKILLs all children at once (model workers and the ballast process), which frees the wired memory."""
        import psutil
        while not self._stop.is_set():
            w = wired_bytes_fast()
            if w > self.wired_abort_bytes and not self.abort.is_set():
                self.abort_reason = f"wired {w / 2**30:.2f} GiB above guard {self.wired_abort_bytes / 2**30:.2f} GiB"
                self.abort.set()
                for ch in psutil.Process().children(recursive=True):
                    try:
                        ch.kill()
                    except Exception:
                        pass
                return
            self._stop.wait(0.1)

    def stop(self) -> None:
        self._stop.set()
        if self._thr:
            self._thr.join(timeout=2)

    def _loop(self) -> None:
        """Never let a stalled helper kill the guard: any sampling error is counted and the loop continues."""
        crit_since: float | None = None
        low_since: float | None = None
        unread_since: float | None = None
        while not self._stop.is_set():
            try:
                s = take_sample()
            except Exception:                      # a stalled vm_stat/sysctl must not disarm the aborts
                self.sample_errors += 1
                if self.samples and time.monotonic() - self._last_ok > self.stall_abort_s and not self.abort.is_set():
                    self.abort_reason = f"telemetry stalled > {self.stall_abort_s:.0f}s (system likely in distress)"
                    self.abort.set()
                self._stop.wait(1.0 / self.hz)
                continue
            self._last_ok = time.monotonic()
            self.samples.append(s)
            if s.swap_used > self.swap_cap_bytes and not self.abort.is_set():
                self.abort_reason = f"swap {s.swap_used / 2**30:.1f} GiB > cap"
                self.abort.set()
            if s.pressure < 0:
                unread_since = unread_since or s.t
                if s.t - unread_since > self.pressure_unreadable_abort_s and not self.abort.is_set():
                    self.abort_reason = "memory pressure level unreadable"
                    self.abort.set()
            else:
                unread_since = None
            if s.pressure >= 4:
                crit_since = crit_since or s.t
                if s.t - crit_since > self.critical_grace_s and not self.abort.is_set():
                    self.abort_reason = "critical memory pressure sustained"
                    self.abort.set()
            else:
                crit_since = None
            if s.avail < self.avail_floor_bytes:
                low_since = low_since or s.t
                if s.t - low_since > self.floor_grace_s and not self.abort.is_set():
                    self.abort_reason = f"avail {s.avail / 2**30:.2f} GiB below floor"
                    self.abort.set()
            else:
                low_since = None
            self._stop.wait(1.0 / self.hz)

    def dump_csv(self, path: str) -> None:
        import csv
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(asdict(Sample(*[0] * 15)).keys()))
            w.writeheader()
            for s in self.samples:
                w.writerow(asdict(s))
