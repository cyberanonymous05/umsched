"""GPU energy and GPU performance states from IOReport (no root, read-only; Amendment 52). "Energy Model / GPU Energy" is a counter in nJ; "GPU Stats / GPU Performance States / GPUPH" is the
time spent off and in each performance state (the names P1, P2, ... carry no frequency, so only their order is used); "PPM Target as % of Max GPU Power" is the power target the SoC sets for the GPU.
The energy counter was not checked against an external meter: use it for comparisons on one machine only."""
from __future__ import annotations
import ctypes, sys, time
from ctypes import c_int64
from umsched.membw import cf, io, _S, _T, V

io.IOReportChannelGetSubGroup.restype = V; io.IOReportChannelGetSubGroup.argtypes = [V]
io.IOReportSimpleGetIntegerValue.restype = c_int64; io.IOReportSimpleGetIntegerValue.argtypes = [V, V]
cf.CFArrayCreateMutable.restype = V; cf.CFArrayCreateMutable.argtypes = [V, ctypes.c_long, V]; cf.CFArrayAppendValue.argtypes = [V, V]; cf.CFDictionarySetValue.argtypes = [V, V, V]
_ARRCB = ctypes.addressof(ctypes.c_char.in_dll(cf, "kCFTypeArrayCallBacks"))


def _pct(label):
    """Midpoint of a '10-19%' label, the number of a '100%' one, None otherwise."""
    p = label.strip().rstrip("%").split("-")
    return sum(map(float, p)) / len(p) if all(x.replace(".", "", 1).isdigit() for x in p) else None


class Soc:
    """Usage: s = Soc(); a = s.sample(); ...; s.stats(a, s.sample()) -> dict(gpu_j, secs, gpu_w, active, pmean, ppm); samples are released by stats()."""
    def __init__(self):
        self._key = _S("IOReportChannels"); self._subs = []
        for g, sg, want in (("Energy Model", None, "GPU Energy"), ("GPU Stats", "GPU Performance States", "GPUPH"), ("GPU Stats", "PPM Target as % of Max GPU Power", "GPU_PPM")):
            ch = io.IOReportCopyChannelsInGroup(_S(g), _S(sg) if sg else None, 0, 0, 0); sc = V(); m = cf.CFDictionaryCreateMutableCopy(None, 0, ch) if ch else None
            if m:                       # keep only the wanted channel: sampling all 169 energy channels takes about 5 ms
                arr, keep = cf.CFDictionaryGetValue(ch, self._key), cf.CFArrayCreateMutable(None, 0, _ARRCB)
                for i in range(cf.CFArrayGetCount(arr)):
                    c = cf.CFArrayGetValueAtIndex(arr, i)
                    if _T(io.IOReportChannelGetChannelName(c)) == want: cf.CFArrayAppendValue(keep, c)
                if not cf.CFArrayGetCount(keep): raise RuntimeError(f"IOReport channel {want} is missing")
                cf.CFDictionarySetValue(m, self._key, keep)
            sub = io.IOReportCreateSubscription(None, m, ctypes.byref(sc), 0, None) if m else None
            if not sub: raise RuntimeError(f"IOReport {g} / {sg} is not readable on this system")
            self._subs.append((sub, sc))

    def sample(self): return (time.perf_counter(), [io.IOReportCreateSamples(s, c, None) for s, c in self._subs])

    def stats(self, a, b) -> dict:
        out = dict(secs=b[0] - a[0], gpu_j=None, active=None, pmean=None, ppm=None)
        for x, y in zip(a[1], b[1]):
            d = io.IOReportCreateSamplesDelta(x, y, None); arr = cf.CFDictionaryGetValue(d, self._key)
            for i in range(cf.CFArrayGetCount(arr)):
                c = cf.CFArrayGetValueAtIndex(arr, i); n = _T(io.IOReportChannelGetChannelName(c)); k = io.IOReportStateGetCount(c)
                if n == "GPU Energy": out["gpu_j"] = io.IOReportSimpleGetIntegerValue(c, None) / 1e9
                elif n == "GPUPH":
                    st = [(_T(io.IOReportStateGetNameForIndex(c, j)), io.IOReportStateGetResidency(c, j)) for j in range(k)]; tot = sum(v for _, v in st); on = [(int(s[1:]), v) for s, v in st if s[:1] == "P" and s[1:].isdigit()]; act = sum(v for _, v in on)
                    out["active"] = act / tot if tot else None; out["pmean"] = sum(p * v for p, v in on) / act if act else None
                elif n == "GPU_PPM":
                    st = [(_T(io.IOReportStateGetNameForIndex(c, j)), io.IOReportStateGetResidency(c, j)) for j in range(k)]; tot = sum(v for _, v in st)
                    out["ppm"] = sum(_pct(s) * v for s, v in st if v and _pct(s) is not None) / tot if tot else None
            cf.CFRelease(d)
        for z in a[1]: cf.CFRelease(z)
        out["gpu_w"] = out["gpu_j"] / out["secs"] if out["gpu_j"] is not None and out["secs"] > 0 else None
        return out

    @staticmethod
    def release(s):
        for z in s[1]: cf.CFRelease(z)


if __name__ == "__main__":                     # logger: python -m umsched.socpower OUT.csv [period_s]
    period = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0; m = Soc(); a = m.sample()
    with open(sys.argv[1], "w") as f:
        f.write("t,gpu_w,active,pmean,ppm\n")
        while True:
            time.sleep(period); b = m.sample(); s = m.stats(a, b); a = b
            f.write(f"{time.time():.2f},{s['gpu_w']},{s['active']},{s['pmean']},{s['ppm']}\n"); f.flush()
