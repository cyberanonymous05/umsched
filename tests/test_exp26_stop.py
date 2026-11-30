"""Stop rules of exp26 (Amendment 50): hard guards end the run at once, three soft aborts end it, fewer do not."""
import os, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from experiments.exp26_controller_rerun import rotate, stop_reason

A = lambda r: dict(aborted=True, abort_reason=r, cell="c")


def test_clean_run_continues():
    assert stop_reason([]) == "" and stop_reason([dict(aborted=False, abort_reason="")] * 50) == ""


def test_each_hard_guard_stops_at_first_trip():
    for r in ("wired 13.10 GiB above guard 13.00 GiB", "memory pressure level unreadable", "telemetry stalled > 20s (system likely in distress)"):
        assert stop_reason([dict(aborted=False), A(r)])


def test_soft_aborts_stop_at_three():
    s = A("critical memory pressure sustained"); assert stop_reason([s]) == "" and stop_reason([s, s]) == "" and stop_reason([s, s, A("swap 11.0 GiB > cap")])


def test_hard_reasons_match_the_sampler_text():
    src = open(os.path.join(ROOT, "umsched", "sysmon.py")).read()
    assert 'f"wired {' in src and '"memory pressure level unreadable"' in src and 'f"telemetry stalled' in src


def test_refuses_without_the_saved_work_flag():
    p = subprocess.run([sys.executable, "-m", "experiments.exp26_controller_rerun"], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert p.returncode != 0 and "refusing to start" in p.stderr


def test_rotation_covers_every_position():
    p = ["a", "b", "c"]; assert [rotate(p, i) for i in range(4)] == ["a,b,c", "b,c,a", "c,a,b", "a,b,c"]
