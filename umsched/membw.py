"""System memory bandwidth from the macOS IOReport group "PMP / DCS BW" (no root, no private entitlement). Read-only.
Each channel is a histogram of time over 32 bandwidth bins of 4 GB/s, labelled by their upper edge; the last bin (128) is open-ended, so anything at or above 124 GB/s is
clipped. Time spent in each bin between two samples gives the mean, with bin centres. Checked against known traffic in experiments/exp27_membw.py --validate."""
from __future__ import annotations
import ctypes, sys, time
from ctypes import c_char_p, c_int, c_int64, c_long, c_uint32, c_uint64, c_void_p as V

cf = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"); io = ctypes.CDLL("/usr/lib/libIOReport.dylib")
cf.CFStringCreateWithCString.restype = V; cf.CFStringCreateWithCString.argtypes = [V, c_char_p, c_uint32]
cf.CFDictionaryGetValue.restype = V; cf.CFDictionaryGetValue.argtypes = [V, V]
cf.CFArrayGetCount.restype = c_long; cf.CFArrayGetCount.argtypes = [V]; cf.CFArrayGetValueAtIndex.restype = V; cf.CFArrayGetValueAtIndex.argtypes = [V, c_long]
cf.CFStringGetCString.argtypes = [V, c_char_p, c_long, c_uint32]; cf.CFStringGetCString.restype = c_int
cf.CFDictionaryCreateMutableCopy.restype = V; cf.CFDictionaryCreateMutableCopy.argtypes = [V, c_long, V]; cf.CFRelease.argtypes = [V]
io.IOReportCopyChannelsInGroup.restype = V; io.IOReportCopyChannelsInGroup.argtypes = [V, V, c_uint64, c_uint64, c_uint64]
io.IOReportChannelGetChannelName.restype = V; io.IOReportChannelGetChannelName.argtypes = [V]
io.IOReportCreateSubscription.restype = V; io.IOReportCreateSubscription.argtypes = [V, V, ctypes.POINTER(V), c_uint64, V]
io.IOReportCreateSamples.restype = V; io.IOReportCreateSamples.argtypes = [V, V, V]
io.IOReportCreateSamplesDelta.restype = V; io.IOReportCreateSamplesDelta.argtypes = [V, V, V]
io.IOReportStateGetCount.restype = c_int; io.IOReportStateGetCount.argtypes = [V]
io.IOReportStateGetNameForIndex.restype = V; io.IOReportStateGetNameForIndex.argtypes = [V, c_int]
io.IOReportStateGetResidency.restype = c_int64; io.IOReportStateGetResidency.argtypes = [V, c_int]
CH = ("AMCC RD", "AMCC WR", "AMCC RD+WR")


def _S(s): return cf.CFStringCreateWithCString(None, s.encode(), 0x08000100)
def _T(p):
    b = ctypes.create_string_buffer(256); return b.value.decode() if p and cf.CFStringGetCString(p, b, 256, 0x08000100) else ""


class MemBW:
    """Usage: m = MemBW(); a = m.sample(); ...; m.stats(a, m.sample()) -> {channel: dict(mean, clipped, hi100, total)}; samples are released by stats()."""
    def __init__(self):
        ch = io.IOReportCopyChannelsInGroup(_S("PMP"), _S("DCS BW"), 0, 0, 0); self._sc = V()
        m = cf.CFDictionaryCreateMutableCopy(None, 0, ch) if ch else None
        self._sub = io.IOReportCreateSubscription(None, m, ctypes.byref(self._sc), 0, None) if m else None; self._key = _S("IOReportChannels")
        if not self._sub: raise RuntimeError("IOReport PMP / DCS BW is not readable on this system")

    def sample(self): return io.IOReportCreateSamples(self._sub, self._sc, None)

    def stats(self, a, b) -> dict:
        d = io.IOReportCreateSamplesDelta(a, b, None); cf.CFRelease(a); arr = cf.CFDictionaryGetValue(d, self._key); out = {}
        for i in range(cf.CFArrayGetCount(arr)):
            c = cf.CFArrayGetValueAtIndex(arr, i); n = _T(io.IOReportChannelGetChannelName(c))
            if n not in CH: continue
            st = [(float(_T(io.IOReportStateGetNameForIndex(c, j)).strip().replace("GB/s", "")), io.IOReportStateGetResidency(c, j)) for j in range(io.IOReportStateGetCount(c))]; tot = sum(v for _, v in st)
            if tot: out[n] = dict(mean=sum((e - 2) * v for e, v in st) / tot, clipped=sum(v for e, v in st if e >= 128) / tot, hi100=sum(v for e, v in st if e > 100) / tot, total=tot)
        cf.CFRelease(d); return out


if __name__ == "__main__":                     # logger: python -m umsched.membw OUT.csv [period_s]
    period = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0; m = MemBW(); a = m.sample()
    with open(sys.argv[1], "w") as f:
        f.write("t,rd,wr,rdwr,hi100,clipped\n")
        while True:
            time.sleep(period); b = m.sample(); s = m.stats(a, b); a = b; v = s.get("AMCC RD+WR")
            if v: f.write(f"{time.time():.2f},{s['AMCC RD']['mean']:.2f},{s['AMCC WR']['mean']:.2f},{v['mean']:.2f},{v['hi100']:.3f},{v['clipped']:.3f}\n"); f.flush()
