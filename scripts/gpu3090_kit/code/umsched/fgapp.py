"""Real-ish foreground load for Study B: (1) episodic memory demand ("pulse") and (2) a real-app latency probe (headless Chrome).

Pulse: a child process that allocates `gib` of NON-wired, ~2.7x-compressible memory (6 KiB random + 10 KiB zeros per 16 KiB page, touched) while ON and frees it while OFF,
following a schedule of (state, seconds) segments relative to start().
ChromeProbe: back-to-back launches of headless Chrome (fresh profile, fixed heavy local page); the wall time of each launch is the app-latency sample.
"""
from __future__ import annotations

import csv
import mmap
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time

import numpy as np

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
PAGE = 16384
GIB = 1 << 30
SCHEDULE = [("off", 20.0), ("on", 40.0), ("off", 20.0), ("on", 40.0)]      # 120 s


def _fill(buf: mmap.mmap, nbytes: int, rng) -> None:
    arr = np.frombuffer(buf, dtype=np.uint8)
    pages = nbytes // PAGE
    for s in range(0, pages, 2048):
        n = min(2048, pages - s)
        blk = np.zeros((n, PAGE), dtype=np.uint8)
        blk[:, :6144] = rng.integers(0, 256, size=(n, 6144), dtype=np.uint8)
        arr[s * PAGE:(s + n) * PAGE] = blk.reshape(-1)


def _pulse_child(gib: float, t0: float, ppid: int, log_path: str) -> None:
    rng = np.random.default_rng(1)
    nbytes = int(gib * GIB)
    f = open(log_path, "w", newline="")
    w = csv.writer(f); w.writerow(["t", "state"])
    print("READY", flush=True)
    buf = None
    for state, secs in SCHEDULE:
        while time.time() < t0 and os.getppid() == ppid:
            time.sleep(0.05)
        seg_end = time.time() + secs
        w.writerow([round(time.time(), 3), state]); f.flush()
        view = None
        if state == "on":
            buf = mmap.mmap(-1, nbytes); _fill(buf, nbytes, rng)
            view = np.frombuffer(buf, dtype=np.uint8)
        elif buf is not None:
            buf.close(); buf = None                           # no numpy view may be alive here (BufferError otherwise)
        while time.time() < seg_end and os.getppid() == ppid:
            if view is not None:                              # keep the working set warm: touch a few pages per tick
                for i in rng.integers(0, nbytes // PAGE, size=64):
                    view[int(i) * PAGE] ^= 1
            time.sleep(0.05)
        view = None                                           # release the exported buffer before the next segment closes the map
        if os.getppid() != ppid:
            break
    f.close()


class Pulse:
    def __init__(self, gib: float, log_path: str):
        self.gib, self.log, self.proc, self.t0 = gib, log_path, None, 0.0

    def start(self) -> "Pulse":
        self.t0 = time.time() + 0.5
        self.proc = subprocess.Popen([sys.executable, "-m", "umsched.fgapp", "pulse", str(self.gib), str(self.t0),
                                      str(os.getpid()), self.log], stdout=subprocess.PIPE, text=True)
        assert self.proc.stdout.readline().strip() == "READY"
        return self

    def stop(self) -> None:
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None


def make_page(path: str, n_nodes: int = 30000) -> None:
    rows = "".join(f'<div class="r"><span>item {i}</span><b>{i * 7 % 997}</b><i>lorem ipsum dolor sit amet</i></div>' for i in range(n_nodes))
    open(path, "w").write("<!doctype html><meta charset=utf-8><style>.r{display:flex;gap:8px;font:12px sans-serif}"
                          "b{color:#c33}i{color:#888}</style><body>" + rows + "<script>document.title=document.querySelectorAll('div').length</script>")


PYAPP = (
    "import numpy as np, pandas as pd, scipy.stats as st, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt, sys;"
    "r=np.random.default_rng(0); n=600_000; df=pd.DataFrame({'k':r.integers(0,500,n),'x':r.normal(size=n),'y':r.normal(size=n)});"
    "g=df.groupby('k').agg(mx=('x','mean'),sy=('y','std')); c=st.pearsonr(df.x,df.y)[0]; fig,ax=plt.subplots(); ax.hist(df.x,bins=80);"
    "fig.savefig(sys.argv[1]); print(len(g), c)"
)


class ChromeProbe(threading.Thread):
    """Launch headless Chrome back-to-back; record wall time of each launch to csv (t_unix, wall_s, ok)."""

    def __init__(self, out_csv: str, workdir: str, period_s: float = 1.0, timeout_s: float = 12.0, kind: str = "chrome"):
        super().__init__(daemon=True)
        self.out_csv, self.workdir, self.period, self.timeout = os.path.abspath(out_csv), os.path.abspath(workdir), period_s, timeout_s
        self.kind = kind
        self.stop_evt = threading.Event()
        self.rows: list[tuple[float, float, int]] = []

    def run(self) -> None:
        os.makedirs(self.workdir, exist_ok=True)
        page = os.path.join(self.workdir, "heavy.html")
        make_page(page)
        i = 0
        while not self.stop_evt.is_set():
            prof = tempfile.mkdtemp(prefix="prof_", dir=self.workdir)
            shot = os.path.join(prof, "o.png")
            t = time.time(); t0 = time.perf_counter(); ok = 1
            if self.kind == "pyapp":
                cmd = [sys.executable, "-c", PYAPP, shot]
            else:
                cmd = [CHROME, "--headless=new", "--disable-gpu", "--no-first-run", "--no-default-browser-check",
                                     "--disable-background-networking", "--disable-default-apps", "--disable-sync", "--disable-component-update",
                                     "--disable-extensions", "--no-pings",
                                     f"--user-data-dir={prof}", f"--screenshot={shot}", "--window-size=1280,800", f"file://{page}"]
            proc = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
            try:
                proc.wait(timeout=self.timeout)
                ok = int(os.path.exists(shot) and proc.returncode == 0)
            except subprocess.TimeoutExpired:
                ok = 0
            finally:
                try:                      # always reap the whole process group (helpers linger after a hang)
                    os.killpg(proc.pid, 9)
                except (ProcessLookupError, PermissionError):
                    pass
            self.rows.append((t, time.perf_counter() - t0, ok))
            shutil.rmtree(prof, ignore_errors=True)
            i += 1
            self.stop_evt.wait(self.period)
        with open(self.out_csv, "w", newline="") as f:
            w = csv.writer(f); w.writerow(["t", "wall_s", "ok"]); w.writerows(self.rows)

    def stop(self) -> None:
        self.stop_evt.set()
        self.join(timeout=self.timeout + 5)


if __name__ == "__main__":
    if sys.argv[1] == "pulse":
        _pulse_child(float(sys.argv[2]), float(sys.argv[3]), int(sys.argv[4]), sys.argv[5])
