#!/usr/bin/env python3
"""GPU temperature guard for the 3090 kit. Standard library only.

Runs one command in its own process group, polls nvidia-smi every POLL seconds and appends to OUT/gpu_log.csv.
If the GPU reaches LIMIT degrees C in 3 polls in a row, it kills the command's whole process group, writes OUT/GUARD_TRIPPED and exits 99.
A tripped guard is final: run_all.sh refuses to start again while OUT/GUARD_TRIPPED exists. Nothing is retried.
It never changes any GPU setting (no power limit, clock or fan commands); it only reads.

usage: guard.py --out DIR --gpu INDEX --name TASK [--limit 88] [--poll 10] -- command args...
"""
from __future__ import annotations

import argparse
import os
import signal
import subprocess
import sys
import time

QUERY = "temperature.gpu,memory.used,memory.total,power.draw,utilization.gpu,clocks.sm"


def read(gpu: str, cmd: str | None) -> list[str] | None:
    try:
        if cmd:                                                      # test hook: a command that prints one CSV line
            s = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=20).stdout
        else:
            s = subprocess.run(["nvidia-smi", "-i", gpu, f"--query-gpu={QUERY}", "--format=csv,noheader,nounits"],
                               capture_output=True, text=True, timeout=20).stdout
        v = [x.strip() for x in s.strip().splitlines()[0].split(",")]
        float(v[0])                                                  # unparsable temperature counts as a failed read
        return v
    except Exception:                                                # noqa: BLE001
        return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--gpu", required=True)
    ap.add_argument("--name", required=True)
    ap.add_argument("--limit", type=float, default=88.0)
    ap.add_argument("--poll", type=float, default=10.0)
    ap.add_argument("cmd", nargs=argparse.REMAINDER)
    a = ap.parse_args()
    cmd = a.cmd[1:] if a.cmd and a.cmd[0] == "--" else a.cmd
    if not cmd:
        print("guard: no command", file=sys.stderr); return 2
    test_cmd = os.environ.get("GUARD_TEST_QUERY")
    os.makedirs(a.out, exist_ok=True)
    log_path = os.path.join(a.out, "gpu_log.csv")
    new = not os.path.exists(log_path)
    log = open(log_path, "a")
    if new:
        log.write("time,task," + QUERY.replace(".", "_") + "\n")
    first = read(a.gpu, test_cmd)
    if first is None:
        print("guard: cannot read the GPU temperature; refusing to start the task", file=sys.stderr); return 3
    child = subprocess.Popen(cmd, start_new_session=True)
    hot, misses = 0, 0
    while True:
        try:
            rc = child.wait(timeout=a.poll)
            log.close()
            return rc
        except subprocess.TimeoutExpired:
            pass
        v = read(a.gpu, test_cmd)
        if v is None:
            misses += 1
            if misses >= 6:                                          # one minute blind: stop rather than run unmonitored
                reason = "guard could not read the GPU for 6 polls in a row"
                break
            continue
        misses = 0
        log.write(time.strftime("%Y-%m-%d %H:%M:%S") + f",{a.name}," + ",".join(v) + "\n"); log.flush()
        temp = float(v[0])
        hot = hot + 1 if temp >= a.limit else 0
        if hot >= 3:
            reason = f"GPU temperature {temp:.0f} C >= {a.limit:.0f} C in 3 polls in a row"
            break
    try:
        os.killpg(child.pid, signal.SIGTERM)
        try:
            child.wait(timeout=30)
        except subprocess.TimeoutExpired:
            os.killpg(child.pid, signal.SIGKILL); child.wait()
    except ProcessLookupError:
        pass
    with open(os.path.join(a.out, "GUARD_TRIPPED"), "w") as f:
        f.write(f"{time.strftime('%Y-%m-%d %H:%M:%S')} task {a.name}: {reason}. Task killed. Do not rerun; report to the authors.\n")
    log.close()
    print(f"guard: STOPPED task {a.name}: {reason}", file=sys.stderr)
    return 99


if __name__ == "__main__":
    sys.exit(main())
