"""Exp 01 -- does a memory cliff exist on this machine, and what shape does it take?

Sweep: wired ballast (shrinks usable RAM) x context length, with the chosen models resident.
For each cell, run `reps` single requests and record TTFT, decode latency, errors and host
memory telemetry. Safety: Sampler aborts the cell on sustained critical pressure / big swap.

Usage:
  python -m experiments.exp01_cliff --models reasoner --ballast 0,2,4 --ctx 2048,8192 --reps 2
"""
from __future__ import annotations

import argparse
import os
import time

from umsched import sysmon
from umsched.ballast import Ballast, GIB
from umsched.runner import Stack, env_info, run_trace, save_run
from umsched.worker import Request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="reasoner", help="comma list from STACK keys (all resident)")
    ap.add_argument("--target", default=None, help="model that receives requests (default: last of --models)")
    ap.add_argument("--ballast", default="0", help="GiB wired ballast levels, comma list")
    ap.add_argument("--ctx", default="2048,8192", help="prompt lengths (tokens)")
    ap.add_argument("--gen", type=int, default=128)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--kv-bits", type=int, default=0)
    ap.add_argument("--prefill-step", type=int, default=0, help="0 = mlx_lm default (2048)")
    ap.add_argument("--ballast-mode", default="wired", choices=["wired", "swappable", "swappable_incompressible"], help="emulation mode; swappable pages can be compressed/swapped by the OS")
    ap.add_argument("--swap-cap-gib", type=float, default=3.0)
    ap.add_argument("--cooldown", type=float, default=20.0)
    ap.add_argument("--tag", default="pilot")
    ap.add_argument("--wired-ceiling-gib", type=float, default=0.0,
                    help="refuse cells whose predicted wired memory exceeds this (0 = 13/16 of this machine's RAM; see umsched/safety.py)")
    a = ap.parse_args()

    keys = a.models.split(",")
    target = a.target or keys[-1]
    import psutil
    from umsched import safety
    ceiling = a.wired_ceiling_gib or safety.WIRED_CEILING_GIB * psutil.virtual_memory().total / (16 * GIB)
    outroot = os.path.join(ROOT, "results", "raw", f"exp01_{a.tag}_{int(time.time())}")
    for b in [float(x) for x in a.ballast.split(",")]:
        for ctx in [int(x) for x in a.ctx.split(",")]:
            cell = f"b{b:g}_c{ctx}"
            # the gate always runs; non-wired ballast adds no wired memory, so only the stack's own prediction counts
            v = safety.check_cell(keys, target, ctx, a.gen, b if a.ballast_mode == "wired" else 0.0, kv_bits=a.kv_bits or 16,
                                  prefill_step=a.prefill_step or 2048, ceiling_gib=ceiling)
            if not v.ok:                         # three panics on the first machine all occurred at 93% of RAM wired
                print(f"[{cell}] REFUSED by the wired-memory gate: {v.detail}", flush=True)
                continue
            time.sleep(a.cooldown)  # let compressor/thermal settle between cells
            base = sysmon.take_sample()
            sampler = sysmon.Sampler(hz=4, swap_cap_bytes=int(a.swap_cap_gib * GIB) + sysmon.swap_used_bytes())
            meta = {"cell": cell, "ballast_gib": b, "ctx": ctx, "models": keys, "target": target,
                    "gen": a.gen, "reps": a.reps, "kv_bits": a.kv_bits, "prefill_step": a.prefill_step, "ballast_mode": a.ballast_mode,
                    "avail_before_ballast": base.avail, "swap_before": base.swap_used, "env": env_info()}
            results: list[dict] = []
            try:
                with Ballast(int(b * GIB), wired=(a.ballast_mode == "wired"), incompressible=(a.ballast_mode == "swappable_incompressible")):
                    sampler.start()
                    time.sleep(3)  # let the OS reclaim/compress before measuring
                    meta["avail_after_ballast"] = sysmon.take_sample().avail
                    stack = Stack(keys)
                    ok = stack.start()
                    meta["load_info"], meta["load_ok"], meta["load_error"] = stack.load_info, ok, stack.error
                    meta["avail_after_load"] = sysmon.take_sample().avail
                    if ok:
                        trace = [Request(rid=i, model=target, n_prompt=ctx, n_gen=a.gen,
                                         corpus_off=i * 100_000, t_arrival=i * 0.0,
                                         kv_bits=a.kv_bits or None, prefill_step=a.prefill_step or None) for i in range(a.reps)]
                        # run serially: submit next only after previous finishes
                        for r in trace:
                            r.t_arrival = 0.0
                            results += run_trace(stack, [r], sampler, hard_timeout_s=600)
                            if sampler.abort.is_set():
                                break
                    stack.stop()
            except Exception as e:
                meta["cell_error"] = f"{type(e).__name__}: {e}"
            finally:
                sampler.stop()
            meta["aborted"], meta["abort_reason"] = sampler.abort.is_set(), sampler.abort_reason
            save_run(os.path.join(outroot, cell), meta, results, sampler)
            ttft = [1e3 * (r["t_first"] - r["t_arrival"]) for r in results if not r["error"] and r["t_first"]]
            print(f"[{cell}] n={len(results)} err={sum(bool(r['error']) for r in results)} "
                  f"ttft_ms={ttft} abort={meta['aborted']} {meta['abort_reason']} "
                  f"avail_gib={meta.get('avail_after_load', 0) / GIB:.2f}", flush=True)
    print("OUT", outroot)


if __name__ == "__main__":
    main()
