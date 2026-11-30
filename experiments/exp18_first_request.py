"""Exp 18 -- first request after an idle model's weights may have been swapped out (PREREGISTRATION Amendment 34).
Four models resident. Per model, 2K-token request x 32 tokens, at five moments: B baseline (warm), I after 60 s idle, then incompressible swappable ballast of --ballast GiB is applied and the stack idles
--idle s: P1 first request after pressure, P2 second request. Worker RSS is logged before and after the pressure. Not wired ballast: wired memory stays at the idle stack's level.
Usage: python -m experiments.exp18_first_request --ballast 8 --reps 3
"""
from __future__ import annotations

import argparse, json, os, time
import psutil
from umsched import safety, sysmon
from umsched.ballast import Ballast, GIB
from umsched.runner import Stack, env_info, run_trace
from umsched.worker import Request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
KEYS = ["router", "extractor", "summarizer", "reasoner"]


def one(stack, sampler, model, rid):
    r = Request(rid=rid, model=model, n_prompt=2048, n_gen=32, corpus_off=rid * 100_000, t_arrival=0.0)
    res = run_trace(stack, [r], sampler, hard_timeout_s=300)
    x = res[0]
    return dict(model=model, ttft_s=(x["t_first"] - x["t_arrival"]) if x["t_first"] else None, error=x["error"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ballast", type=float, default=8.0)
    ap.add_argument("--idle", type=float, default=90.0)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--swap-cap-gib", type=float, default=12.0)
    a = ap.parse_args()
    v = safety.check_cell(KEYS, "reasoner", 2048, 32, 0.0)
    if not v.ok:
        print("SAFETY REFUSED", v.detail); return
    out = os.path.join(ROOT, "results", "raw", f"exp18_first_request_{int(time.time())}"); os.makedirs(out, exist_ok=True)
    rows, rid = [], 0
    for rep in range(a.reps):
        time.sleep(20)
        sampler = sysmon.Sampler(hz=4, swap_cap_bytes=int(a.swap_cap_gib * GIB) + sysmon.swap_used_bytes(), wired_abort_bytes=int(13.0 * GIB)).start()
        stack = Stack(KEYS)
        if not stack.start():
            print("stack failed", stack.error); sampler.stop(); continue
        def rss(): return {k: psutil.Process(p.pid).memory_info().rss / GIB for k, p in stack.procs.items() if p.is_alive()}
        def phase(name):
            nonlocal rid
            for m in KEYS:
                rid += 1; d = one(stack, sampler, m, rid); d.update(rep=rep, phase=name); rows.append(d)
            print(rep, name, [round(r["ttft_s"], 2) if r["ttft_s"] else None for r in rows[-4:]], flush=True)
        phase("B_warm"); phase("B2_warm")
        time.sleep(60); phase("I_after_idle")
        rss0 = rss(); swap0 = sysmon.swap_used_bytes()
        with Ballast(int(a.ballast * GIB), wired=False, incompressible=True):
            time.sleep(a.idle)
            rss1 = rss(); swap1 = sysmon.swap_used_bytes()
            if sampler.abort.is_set():
                print("ABORT:", sampler.abort_reason); break
            phase("P1_first_after_pressure"); phase("P2_second")
        rows.append(dict(rep=rep, phase="meta", rss_before=rss0, rss_after_pressure=rss1, swap_before_gib=swap0 / GIB, swap_during_gib=swap1 / GIB, wired_max_gib=max(s.wired for s in sampler.samples) / GIB, aborted=sampler.abort.is_set(), reason=sampler.abort_reason))
        stack.stop(); sampler.stop()
    json.dump(rows, open(os.path.join(out, "rows.json"), "w"), indent=1, default=float)
    print("OUT", out)


if __name__ == "__main__":
    main()
