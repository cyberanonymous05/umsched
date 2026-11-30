"""Exp 03 -- policy comparison on identical traces under identical memory budgets.

Usage:
  python -m experiments.exp03_policies --policies unmanaged,fixedkv8,edf_cap2,pressure_aware \
      --ballast 0,2 --load 1,2 --dur 90 --seeds 1,2,3
"""
from __future__ import annotations

import argparse
import copy
import dataclasses
import os
import time

from umsched import sysmon
from umsched.ballast import Ballast, GIB
from umsched.policies import POLICIES
from umsched.runner import Stack, env_info, run_trace_policy, save_run
from umsched.victim import Victim
from umsched.fgapp import ChromeProbe, Pulse
from umsched.workload import DEFAULT_STREAMS, make_trace, make_trace_azure

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def start_fg(a, cell_dir: str):
    """Start the Study-B foreground load (pulse process + Chrome probe) if requested; returns handles for stop_fg."""
    pulse = Pulse(a.pulse_gib, os.path.join(cell_dir, "pulse.csv")).start() if a.pulse_gib > 0 else None
    probe = None
    if a.probe in ("chrome", "pyapp"):
        probe = ChromeProbe(os.path.join(cell_dir, "probe.csv"), os.path.join(ROOT, "results", "tmp", a.probe), kind=a.probe)
        probe.start()
    return pulse, probe


def stop_fg(fg) -> None:
    pulse, probe = fg
    if probe:
        probe.stop()
    if pulse:
        pulse.stop()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="router,extractor,summarizer,reasoner")
    ap.add_argument("--policies", default="unmanaged,pressure_aware")
    ap.add_argument("--ballast", default="0")
    ap.add_argument("--load", default="1.0")
    ap.add_argument("--seeds", default="1")
    ap.add_argument("--dur", type=float, default=90.0)
    ap.add_argument("--bursty", action="store_true")
    ap.add_argument("--trace", default="synthetic", choices=["synthetic", "azure_conv", "azure_code"])
    ap.add_argument("--rate", type=float, default=1.0, help="mean total req/s for azure traces (times --load)")
    ap.add_argument("--swap-cap-gib", type=float, default=3.0)
    ap.add_argument("--cooldown", type=float, default=20.0)
    ap.add_argument("--victim-gib", type=float, default=0.0, help="cold working set of the foreground victim app (0 = off)")
    ap.add_argument("--pulse-gib", type=float, default=0.0, help="Study B: episodic foreground memory demand (GiB, non-wired); 0 = off")
    ap.add_argument("--probe", default="", choices=["", "chrome", "pyapp"], help="Study B: real foreground-app latency probe")
    ap.add_argument("--wired-abort-gib", type=float, default=0.0, help="guard: kill every child process if system wired memory exceeds this (0 = off); the sweep stops after a trip")
    ap.add_argument("--ballast-mode", default="wired", choices=["wired", "swappable_incompressible"])
    ap.add_argument("--tag", default="pilot")
    ap.add_argument("--out", default=None, help="fixed run dir name under results/raw (enables resume)")
    ap.add_argument("--swap-budget-gib", type=float, default=400.0, help="stop sweep after this much cumulative swap-out traffic")
    a = ap.parse_args()

    keys = a.models.split(",")
    base_streams = [s for s in DEFAULT_STREAMS if s.model in keys]
    outroot = os.path.join(ROOT, "results", "raw", a.out or f"exp03_{a.tag}_{int(time.time())}")
    os.makedirs(outroot, exist_ok=True)
    swap_traffic = 0.0
    for b in [float(x) for x in a.ballast.split(",")]:
        for lm in [float(x) for x in a.load.split(",")]:
            for seed in [int(x) for x in a.seeds.split(",")]:
                streams = [dataclasses.replace(s, rate_rps=s.rate_rps * lm) for s in base_streams]
                if a.trace == "synthetic":
                    master = make_trace(streams, a.dur, seed, burst_on_s=10 if a.bursty else None,
                                        burst_off_s=20 if a.bursty else 0)
                else:
                    master = make_trace_azure(a.trace.split("_")[1], a.rate * lm, a.dur, seed, models=keys)
                for pol in a.policies.split(","):
                    cell = f"b{b:g}_l{lm:g}_s{seed}_{pol}"
                    if os.path.exists(os.path.join(outroot, cell, "results.json")):
                        print(f"[{cell}] skip (done)", flush=True)
                        continue
                    if swap_traffic > a.swap_budget_gib:
                        print("STOP: cumulative swap budget exhausted", flush=True)
                        print("OUT", outroot)
                        return
                    time.sleep(a.cooldown)
                    trace = copy.deepcopy(master)          # identical trace for every policy
                    sampler = sysmon.Sampler(hz=4, swap_cap_bytes=int(a.swap_cap_gib * GIB) + sysmon.swap_used_bytes(), wired_abort_bytes=int(a.wired_abort_gib * GIB))
                    meta = {"cell": cell, "policy": pol, "ballast_gib": b, "ballast_mode": a.ballast_mode, "ctx": 0, "load": lm, "seed": seed,
                            "models": keys, "n_requests": len(trace), "dur": a.dur, "bursty": a.bursty, "trace": a.trace,
                            "avail_before_ballast": sysmon.take_sample().avail, "swap_before": sysmon.swap_used_bytes(), "env": env_info()}
                    meta["thermal_level_start"], meta["ns_thermal_start"] = sysmon.notify_state(), sysmon.ns_thermal_state()
                    cell_dir = os.path.join(outroot, cell); os.makedirs(cell_dir, exist_ok=True)
                    meta["victim_gib"] = a.victim_gib
                    results: list[dict] = []
                    try:
                        with Ballast(int(b * GIB), hard_cap_gib=max(5.0, b), wired=(a.ballast_mode == "wired"), incompressible=(a.ballast_mode != "wired")), Victim(os.path.join(cell_dir, "victim.csv"), cold_gib=a.victim_gib):
                            sampler.start()
                            time.sleep(3)
                            if pol == "idle":          # control: foreground load only, no model stack
                                fg = start_fg(a, cell_dir)
                                time.sleep(a.dur)
                                stop_fg(fg)
                                raise StopIteration
                            policy = POLICIES[pol]()
                            meta["policy_repr"] = repr(policy)
                            stack = Stack(keys, resident=policy.initial_resident(keys))
                            ok = stack.start()
                            meta.update(load_info=stack.load_info, load_ok=ok, load_error=stack.error,
                                        avail_after_load=sysmon.take_sample().avail)
                            if ok:
                                fg = start_fg(a, cell_dir)
                                meta["mono0"], meta["unix0"] = time.monotonic(), time.time()
                                try:
                                    results = run_trace_policy(stack, trace, sampler, policy,
                                                               hard_timeout_s=a.dur * 6 + 60)
                                finally:
                                    stop_fg(fg)
                            stack.stop()
                    except StopIteration:
                        pass
                    except Exception as e:
                        meta["cell_error"] = f"{type(e).__name__}: {e}"
                    finally:
                        sampler.stop()
                        import psutil
                        for ch in psutil.Process().children(recursive=True):
                            try:
                                ch.terminate()
                            except Exception:
                                pass
                    meta["thermal_level_end"], meta["ns_thermal_end"] = sysmon.notify_state(), sysmon.ns_thermal_state()
                    if sampler.samples:
                        swap_traffic += (sampler.samples[-1].swapouts - sampler.samples[0].swapouts) * 16384 / GIB
                    meta["aborted"], meta["abort_reason"] = sampler.abort.is_set(), sampler.abort_reason
                    save_run(os.path.join(outroot, cell), meta, results, sampler)
                    err = sum(bool(r["error"]) for r in results)
                    print(f"[{cell}] sent={len(trace)} done={len(results)} err/shed={err} "
                          f"abort={meta['aborted']} {meta['abort_reason']}", flush=True)
                    if str(meta["abort_reason"]).startswith("wired"):
                        print("STOP: wired guard tripped; no further cells are started", flush=True)
                        print("OUT", outroot)
                        return
    print("OUT", outroot)


if __name__ == "__main__":
    main()
