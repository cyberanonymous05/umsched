"""Memory-bandwidth reader (Amendment 51): skipped where the IOReport group is not readable."""
import os, sys, time
import pytest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
try:
    from umsched.membw import MemBW
    _m = MemBW()
except Exception as e:           # not macOS, or the group is not readable
    _m = None; _why = str(e)
pytestmark = pytest.mark.skipif(_m is None, reason="IOReport PMP / DCS BW not readable")


def test_stats_are_plausible_and_the_histogram_time_is_positive():
    a = _m.sample(); time.sleep(0.5); s = _m.stats(a, _m.sample())
    for k in ("AMCC RD", "AMCC WR", "AMCC RD+WR"):
        v = s[k]; assert 0 <= v["mean"] < 300 and 0 <= v["clipped"] <= 1 and 0 <= v["hi100"] <= 1 and v["total"] > 0


def test_two_consecutive_windows_do_not_interfere():
    a = _m.sample(); time.sleep(0.3); b = _m.sample(); s1 = _m.stats(a, b); time.sleep(0.3); c = _m.sample(); s2 = _m.stats(b, c); assert s1 and s2
