"""Regression tests for the memory-pressure reader and the safety sampler (Amendment 49).

The reader returned a valid level on its first call in a process and -1 on every later call, because a function-local
`import ctypes.util` made `ctypes` a local name. The sampler treated -1 as "not critical", so the critical-pressure abort
could not fire, and the pressure-aware controllers never saw a warning level.
"""
import os, sys, time
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from umsched import sysmon


def test_reader_is_valid_on_every_call():
    vals = [sysmon.pressure_level() for _ in range(5)]
    assert all(v in (1, 2, 4) for v in vals), vals


def test_sampler_stops_when_pressure_is_unreadable(monkeypatch):
    monkeypatch.setattr(sysmon, "pressure_level", lambda: -1)
    s = sysmon.Sampler(hz=20.0, pressure_unreadable_abort_s=0.5).start()
    try:
        t0 = time.time()
        while not s.abort.is_set() and time.time() - t0 < 5:
            time.sleep(0.05)
        assert s.abort.is_set() and "unreadable" in s.abort_reason, s.abort_reason
    finally:
        s.stop()


def test_sampler_aborts_on_sustained_critical(monkeypatch):
    monkeypatch.setattr(sysmon, "pressure_level", lambda: 4)
    s = sysmon.Sampler(hz=20.0, critical_grace_s=0.3).start()
    try:
        t0 = time.time()
        while not s.abort.is_set() and time.time() - t0 < 5:
            time.sleep(0.05)
        assert s.abort.is_set() and "critical" in s.abort_reason, s.abort_reason
    finally:
        s.stop()


def test_sampler_does_not_abort_at_normal_level(monkeypatch):
    monkeypatch.setattr(sysmon, "pressure_level", lambda: 1)
    s = sysmon.Sampler(hz=20.0, pressure_unreadable_abort_s=0.3).start()
    try:
        time.sleep(1.0)
        assert not s.abort.is_set(), s.abort_reason
    finally:
        s.stop()
