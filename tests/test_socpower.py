"""GPU energy / performance-state reader (Amendment 52): skipped where the IOReport channels are not readable."""
import os, sys, time
import pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    from umsched.socpower import Soc, _pct
    _s = Soc()
except Exception as e:           # not macOS, or the channels are not readable
    _s = None
pytestmark = pytest.mark.skipif(_s is None, reason="IOReport GPU energy not readable")


def test_stats_are_plausible():
    a = _s.sample(); time.sleep(0.5); v = _s.stats(a, _s.sample())
    assert 0 <= v["gpu_j"] < 50 and 0 <= v["active"] <= 1 and (v["pmean"] is None or 1 <= v["pmean"] <= 15) and 0 <= v["ppm"] <= 100 and 0.4 < v["secs"] < 2


def test_consecutive_windows_are_read_independently():
    a = _s.sample(); time.sleep(0.4); b = _s.sample(); time.sleep(0.4); c = _s.sample()
    v1 = _s.stats(a, b); time.sleep(0.3); v2 = _s.stats(b, c); assert v1["gpu_j"] >= 0 and v2["gpu_j"] >= 0


def test_percent_labels(): assert _pct("10-19%") == 14.5 and _pct("100%") == 100 and _pct("OFF") is None
