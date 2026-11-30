"""Exp 02 -- four resident models under a concurrent request trace, vs wired ballast.

Baseline policy here = 'unmanaged': every model is resident, each serves its own FIFO queue,
all contend for the shared memory pool. This is the 'naive on-device deployment' that the
scheduler (later) must beat.

Usage:
  python -m experiments.exp02_load --ballast 0,2 --load 0.5,1,2 --dur 90 --seed 1
"""
from __future__ import annotations

import argparse
import dataclasses
import os
import time

from umsched import sysmon
from umsched.ballast import Ballast, GIB
from umsched.runner import Stack, env_info, run_trace, save_run
from umsched.workload import DEFAULT_STREAMS, make_trace

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="router,extractor,summarizer,reasoner")
    ap.add_argument("--ballast", default="0")
    ap.add_argument("--load", default="1.0", help="multipliers on DEFAULT_STREAMS rates")
    ap.add_argument("--dur", type=float, default=90.0)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--bursty", action="store_true")
    ap.add_argument("--swap-cap-gib", type=float, default=3.0)
    ap.add_argument("--cooldown", type=float, default=20.0)
    ap.add_argument("--tag", default="pilot")
    a = ap.parse_args()

    keys = a.models.split(",")
    streams0 = [s for s in DEFAULT_STREAMS if s.model in keys]
    outroot = os.path.join(ROOT, "results", "raw", f"exp02_{a.tag}_{int(time.time())}")
    for b in [float(x) for x in a.ballast.split(",")]:
        for lm in [float(x) for x in a.load.split(",")]:
            cell = f"b{b:g}_l{lm:g}_s{a.seed}"
            time.sleep(a.cooldown)
            streams = [dataclasses.replace(s, rate_rps=s.rate_rps * lm) for s in streams0]
            trace = make_trace(streams, a.dur, a.seed,
                               burst_on_s=10 if a.bursty else None, burst_off_s=20 if a.bursty else 0)
            base = sysmon.take_sample()
            sampler = sysmon.Sampler(hz=4, swap_cap_bytes=int(a.swap_cap_gib * GIB) + sysmon.swap_used_bytes())
            meta = {"cell": cell, "ballast_gib": b, "ctx": 0, "load": lm, "seed": a.seed, "models": keys,
                    "n_requests": len(trace), "dur": a.dur, "bursty": a.bursty,
                    "avail_before_ballast": base.avail, "swap_before": base.swap_used, "env": env_info()}
            results: list[dict] = []
            try:
                with Ballast(int(b * GIB)):
                    sampler.start()
                    time.sleep(3)
                    stack = Stack(keys)
                    ok = stack.start()
                    meta.update(load_info=stack.load_info, load_ok=ok, load_error=stack.error,
                                avail_after_load=sysmon.take_sample().avail)
                    if ok:
                        results = run_trace(stack, trace, sampler, hard_timeout_s=a.dur * 6 + 60)
                    stack.stop()
            except Exception as e:
                meta["cell_error"] = f"{type(e).__name__}: {e}"
            finally:
                sampler.stop()
            meta["aborted"], meta["abort_reason"] = sampler.abort.is_set(), sampler.abort_reason
            save_run(os.path.join(outroot, cell), meta, results, sampler)
            e2e = sorted(1e3 * (r["t_end"] - r["t_arrival"]) for r in results if not r["error"])
            p = lambda q: e2e[int(q * (len(e2e) - 1))] if e2e else float("nan")
            print(f"[{cell}] sent={len(trace)} done={len(results)} err={sum(bool(r['error']) for r in results)} "
                  f"e2e_ms p50={p(.5):.0f} p95={p(.95):.0f} abort={meta['aborted']} {meta['abort_reason']}", flush=True)
    print("OUT", outroot)


if __name__ == "__main__":
    main()
