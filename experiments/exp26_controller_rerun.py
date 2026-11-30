"""Exp 26 -- the two pressure-aware controllers rerun with the repaired memory-pressure reader (PREREGISTRATION Amendment 50). MEMORY PRESSURE: needs the user's go-ahead with work saved (--i-saved-my-work).
No wired ballast. Four phases, lightest first; every phase has its own unmanaged cells from the same session, and the policy order rotates by seed:
  A chains, no ballast (seeds 1-5)          B Azure trace with and without the browser (seeds 11-15)
  C chains, 6 GiB swappable (seeds 1-5)     D Azure trace, 6 GiB swappable plus the 2 GiB victim (seeds 11-15; adds the default controller)
Commands, durations, swap caps and traces as in Amendments 30, 48, 41 and 42; the wired guard is 13 GiB everywhere (13.5 or none before).
Stop rules: a wired-guard trip, an unreadable pressure level or stalled telemetry ends the experiment; so do three aborted cells of any kind. Nothing is retried."""
from __future__ import annotations

import argparse, csv, glob, json, os, subprocess, sys, threading, time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
HARD = ("wired", "memory pressure level unreadable", "telemetry stalled")
OUT = dict(A="exp26_chain_b0", B="exp26_browser_", C="exp26_chain_swap6", D="exp26_swap6")
CTL = ["unmanaged", "pressure_aware_tuned"]


def stop_reason(metas: list[dict]) -> str:
    """Why the experiment must end, or ''. `metas` are the meta.json contents of every cell so far."""
    ab = [m for m in metas if m.get("aborted")]
    for m in ab:
        if str(m.get("abort_reason", "")).startswith(HARD): return f"{m['abort_reason']} ({m.get('cell')})"
    return f"{len(ab)} aborted cells" if len(ab) >= 3 else ""


def rotate(pols: list[str], i: int) -> str:
    k = i % len(pols); return ",".join(pols[k:] + pols[:k])


def metas() -> list[dict]:
    return [json.load(open(m)) for m in glob.glob(os.path.join(ROOT, "results", "raw", "exp26_*", "*", "meta.json"))]


def run(mod: str, *args) -> None:
    subprocess.run([sys.executable, "-m", f"experiments.{mod}", *args], cwd=ROOT, check=False)
    r = stop_reason(metas())
    if r: print("STOP:", r, flush=True); sys.exit(2)


def chains(i, seed, out, ballast):
    extra = ["--ballast", "6", "--ballast-mode", "swappable_incompressible", "--swap-cap-gib", "10"] if ballast else []
    run("exp16_chains", "--policies", rotate(CTL, i), "--seeds", str(seed), "--dur", "240", "--wired-abort-gib", "13", "--out", out, *extra)


def azure(i, seed, out, pols, *extra):
    run("exp03_policies", "--policies", rotate(pols, i), "--trace", "azure_conv", "--rate", "0.6", "--load", "1", "--seeds", str(seed), "--dur", "90", "--cooldown", "15", "--swap-cap-gib", "10", "--wired-abort-gib", "13", "--out", out, *extra)


def browser_phase(f):
    from umsched import sysmon
    from umsched.browser import Browser
    w = csv.writer(f)
    for i, s in enumerate(range(11, 16)):
        for cond in (("off", "on") if i % 2 == 0 else ("on", "off")):
            if cond == "off":
                azure(i, s, OUT["B"] + "off", CTL, "--ballast", "0"); continue
            with Browser(12, 250) as b:
                ok = b.wait_ready(); print(f"seed {s} browser ready={ok} mem={b.mem_gib():.2f} GiB", flush=True)
                if not ok: print("browser not ready; skipping this condition", flush=True); continue
                stop = threading.Event()
                def log():
                    while not stop.wait(2): w.writerow([s, round(time.time(), 1), round(b.mem_gib(), 3), round(sysmon.swap_used_bytes() / 2 ** 30, 3)]); f.flush()
                th = threading.Thread(target=log, daemon=True); th.start()
                try: azure(i, s, OUT["B"] + "on", CTL, "--ballast", "0")
                finally: stop.set(); th.join()


def main() -> None:
    ap = argparse.ArgumentParser(); ap.add_argument("--i-saved-my-work", action="store_true"); ap.add_argument("--phases", default="ABCD"); a = ap.parse_args()
    if not a.i_saved_my_work: sys.exit("refusing to start: memory-pressure run, needs --i-saved-my-work after the user confirms")
    r = stop_reason(metas())
    if r: sys.exit(f"refusing to start: an earlier cell ended this experiment ({r})")
    for ph in a.phases:
        print(f"phase {ph} {time.strftime('%H:%M:%S')}", flush=True)
        if ph == "A":
            for i in range(5): chains(i, i + 1, OUT["A"], False)
        elif ph == "B":
            with open(os.path.join(ROOT, "results", "exp26_browser_mem.csv"), "a", newline="") as f: browser_phase(f)
        elif ph == "C":
            for i in range(5): chains(i, i + 1, OUT["C"], True)
        elif ph == "D":
            for i in range(5): azure(i, i + 11, OUT["D"], ["unmanaged", "pressure_aware", "pressure_aware_tuned"], "--ballast", "6", "--ballast-mode", "swappable_incompressible", "--victim-gib", "2.0")
    print("OUT done", flush=True)


if __name__ == "__main__":
    main()
