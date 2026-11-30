"""Exp 16 -- chain workload (router -> extractor -> summarizer -> reasoner, closed loop), no ballast (PREREGISTRATION Amendment 30).
Usage: python -m experiments.exp16_chains --policies unmanaged,edf_cap2,pressure_aware_tuned --seeds 1,2,3,4,5 --chain-rate 0.08 --dur 240
"""
from __future__ import annotations

import argparse, copy, os, time

from umsched import safety, sysmon
from umsched.chains import ORDER, build_chains, run_chain_policy
from umsched.policies import POLICIES
from umsched.runner import Stack, env_info, save_run
from umsched.ballast import Ballast, GIB

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--policies", default="unmanaged,edf_cap2,pressure_aware_tuned")
    ap.add_argument("--seeds", default="1,2,3,4,5")
    ap.add_argument("--chain-rate", type=float, default=0.08)
    ap.add_argument("--dur", type=float, default=240.0)
    ap.add_argument("--cooldown", type=float, default=20.0)
    ap.add_argument("--swap-cap-gib", type=float, default=3.0)
    ap.add_argument("--ballast", type=float, default=0.0)
    ap.add_argument("--ballast-mode", default="wired", choices=["wired", "swappable_incompressible"])
    ap.add_argument("--wired-abort-gib", type=float, default=0.0)
    ap.add_argument("--tag", default="chain")
    ap.add_argument("--out", default=None, help="fixed run dir name under results/raw (enables resume)")
    a = ap.parse_args()
    v = safety.check_cell(ORDER, "reasoner", 8192, 64, a.ballast if a.ballast_mode == "wired" else 0.0)
    if not v.ok:
        print("SAFETY REFUSED", v.detail); return
    outroot = os.path.join(ROOT, "results", "raw", a.out or f"exp16_{a.tag}_{int(time.time())}")
    os.makedirs(outroot, exist_ok=True)
    for seed in [int(x) for x in a.seeds.split(",")]:
        firsts0, children0, chain_of = build_chains("conv", a.chain_rate, a.dur, seed)
        for pol in a.policies.split(","):
            cell = f"s{seed}_{pol}"
            if os.path.exists(os.path.join(outroot, cell, "results.json")):
                continue
            time.sleep(a.cooldown)
            firsts, children = copy.deepcopy(firsts0), copy.deepcopy(children0)
            # children share Request objects with firsts only through rid maps, so rebuild the maps on the copies
            by_rid = {r.rid: r for r in firsts}
            for k, c in list(children.items()):
                children[k] = c
            sampler = sysmon.Sampler(hz=4, swap_cap_bytes=int(a.swap_cap_gib * GIB) + sysmon.swap_used_bytes(), wired_abort_bytes=int(a.wired_abort_gib * GIB))
            meta = {"cell": cell, "policy": pol, "seed": seed, "chain_rate": a.chain_rate, "dur": a.dur, "n_chains": len(firsts), "n_requests": len(firsts) + len(children),
                    "ballast_gib": a.ballast, "ballast_mode": a.ballast_mode, "models": ORDER, "chain_of": {str(k): v_ for k, v_ in chain_of.items()}, "env": env_info(), "swap_before": sysmon.swap_used_bytes(), "wired_before": sysmon.wired_bytes_fast(), "thermal_level_start": sysmon.notify_state(), "ns_thermal_start": sysmon.ns_thermal_state()}
            results = []
            try:
                with Ballast(int(a.ballast * GIB), hard_cap_gib=max(5.0, a.ballast), wired=(a.ballast_mode == "wired"), incompressible=(a.ballast_mode != "wired")):
                    sampler.start(); time.sleep(3)
                    policy = POLICIES[pol]()
                    stack = Stack(ORDER, resident=policy.initial_resident(ORDER))
                    ok = stack.start()
                    meta.update(load_ok=ok, load_error=stack.error, load_info=stack.load_info)
                    if ok:
                        results = run_chain_policy(stack, firsts, children, sampler, policy, hard_timeout_s=a.dur + 600)
                    stack.stop()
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
            meta["aborted"], meta["abort_reason"] = sampler.abort.is_set(), sampler.abort_reason
            save_run(os.path.join(outroot, cell), meta, results, sampler)
            print(f"[{cell}] chains={len(firsts)} results={len(results)} err={sum(bool(r['error']) for r in results)} abort={meta['aborted']} {meta['abort_reason']}", flush=True)
            if str(meta["abort_reason"]).startswith("wired"):
                print("STOP: wired guard tripped; no further cells are started", flush=True); print("OUT", outroot)
                return
    print("OUT", outroot)


if __name__ == "__main__":
    main()
