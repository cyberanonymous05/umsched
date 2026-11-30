"""Exp 11 -- is the shielding law a property of demand/capacity, or of this one machine configuration?

A second physical device was not available. Instead we vary the OTHER axes that define an operating point -- how many models
are resident, which one is the target, the context length and the emulated capacity -- and ask whether latency depends on the
combination or only on rho = demand / capacity. If many different (mix, ctx, ballast) triples that share a rho also share a
latency, the characterisation generalises along rho rather than describing one configuration.

Safety: a cell is only scheduled if its PREDICTED rho is <= --rho-max (default 1.05, the highest value survived repeatedly);
the single configuration known to panic the machine (rho ~ 1.28) is never scheduled. Cell order is randomised so thermal drift
cannot correlate with rho.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import time

from umsched import safety, sysmon
from umsched.ballast import Ballast, GIB
from umsched.models import STACK
from umsched.runner import Stack, env_info, run_trace, save_run
from umsched.worker import Request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MIXES = {
    "m1": ["router"],
    "m2": ["router", "extractor"],
    "m3": ["router", "extractor", "summarizer"],
    "m4": ["router", "extractor", "summarizer", "reasoner"],
}
# A small mix only reaches a high rho at a long context, so each mix gets its own context list; all are within the
# models' max_position_embeddings (40960 for the Qwen3 models, 131072 for Llama-3.2).
MIX_CTX = {"m1": [8192, 16384, 32768], "m2": [8192, 16384, 32768], "m3": [4096, 8192, 16384], "m4": [2048, 4096, 8192, 16384]}


def demand_gib(mix: list[str], target: str, ctx: int, gen: int, cal: dict) -> float:
    kv = (ctx + gen) * STACK[target].kv_bytes_per_token(16) / GIB
    return sum(cal[m]["weights_gb"] for m in mix) + cal[target]["workspace_gb"] + kv


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rhos", default="0.55,0.7,0.85,0.95,1.02")
    ap.add_argument("--mixes", default="m1,m2,m3,m4")
    ap.add_argument("--gen", type=int, default=64)
    ap.add_argument("--reps", type=int, default=2)
    ap.add_argument("--rho-max", type=float, default=1.05)
    ap.add_argument("--ballast-max", type=float, default=7.0, help="never wire more than this; 7 GiB alone was survived at 8K context")
    ap.add_argument("--cooldown", type=float, default=25.0)
    ap.add_argument("--swap-cap-gib", type=float, default=4.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--tag", default="rho")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    cal = json.load(open(os.path.join(ROOT, "results", "calibration.json")))["models"]
    skipped: list = []
    base_avail = sysmon.take_sample().avail / GIB
    plan = []
    for mk in a.mixes.split(","):
        mix = MIXES[mk]
        target = mix[-1]
        for ctx in MIX_CTX[mk]:
            D = demand_gib(mix, target, ctx, a.gen, cal)
            for rho in [float(r) for r in a.rhos.split(",")]:
                if rho > a.rho_max:
                    continue
                b = math.floor(max(0.0, base_avail - D / rho) * 10) / 10      # floor => realised rho <= target rho
                if b <= 0 and D / base_avail > rho * 1.02:
                    continue                                                  # cannot reach this rho without more RAM
                rho_pred = D / max(1e-6, base_avail - b)
                if rho_pred > a.rho_max or b > a.ballast_max:
                    continue
                v = safety.check_cell(mix, target, ctx, a.gen, b)      # the real invariant: predicted WIRED memory
                if not v.ok:
                    skipped.append((mk, ctx, b, round(v.predicted_wired_gib, 2)))
                    continue
                plan.append(dict(mix=mk, models=mix, target=target, ctx=ctx, rho_target=rho, ballast=b,
                                 demand_gib=round(D, 2), rho_pred=round(rho_pred, 3)))
    # de-duplicate identical (mix, ctx, ballast)
    seen, uniq = set(), []
    for c in plan:
        k = (c["mix"], c["ctx"], c["ballast"])
        if k not in seen:
            seen.add(k); uniq.append(c)
    random.Random(a.seed).shuffle(uniq)
    if skipped:
        print(f"{len(skipped)} cells REFUSED by the wired-memory gate (ceiling {safety.WIRED_CEILING_GIB} GiB): "
              f"{sorted(set(skipped))[:6]}{' ...' if len(skipped) > 6 else ''}")
    if not uniq:
        print("no cell passes the wired-memory gate on this machine; nothing to run")
        return
    print(f"baseline available {base_avail:.2f} GiB; {len(uniq)} cells, predicted rho "
          f"{min(c['rho_pred'] for c in uniq):.2f}-{max(c['rho_pred'] for c in uniq):.2f} (cap {a.rho_max})")
    for c in uniq:
        print("  ", c)
    if a.dry_run:
        return

    outroot = os.path.join(ROOT, "results", "raw", f"exp11_{a.tag}_{int(time.time())}")
    for i, c in enumerate(uniq):
        cell = f"{c['mix']}_c{c['ctx']}_b{c['ballast']:g}"
        if os.path.exists(os.path.join(outroot, cell, "results.json")):
            continue
        time.sleep(a.cooldown)
        sampler = sysmon.Sampler(hz=4, swap_cap_bytes=int(a.swap_cap_gib * GIB) + sysmon.swap_used_bytes())
        meta = {"cell": cell, "ballast_gib": c["ballast"], "ctx": c["ctx"], "models": c["models"], "target": c["target"],
                "gen": a.gen, "reps": a.reps, "kv_bits": 0, "mix": c["mix"], "rho_target": c["rho_target"],
                "rho_pred": c["rho_pred"], "demand_gib": c["demand_gib"], "base_avail_gib": base_avail,
                "order": i, "thermal_start": sysmon.thermal_state(), "env": env_info()}
        results: list[dict] = []
        try:
            with Ballast(int(c["ballast"] * GIB)):
                sampler.start()
                time.sleep(3)
                meta["avail_after_ballast"] = sysmon.take_sample().avail
                stack = Stack(c["models"])
                ok = stack.start()
                meta.update(load_info=stack.load_info, load_ok=ok, load_error=stack.error,
                            avail_after_load=sysmon.take_sample().avail)
                if ok:
                    for r in range(a.reps):
                        results += run_trace(stack, [Request(rid=r, model=c["target"], n_prompt=c["ctx"],
                                                             n_gen=a.gen, corpus_off=r * 90_000, t_arrival=0.0)],
                                             sampler, hard_timeout_s=600)
                        if sampler.abort.is_set():
                            break
                stack.stop()
        except Exception as e:
            meta["cell_error"] = f"{type(e).__name__}: {e}"
        finally:
            sampler.stop()
        meta["thermal_end"] = sysmon.thermal_state()
        meta["aborted"], meta["abort_reason"] = sampler.abort.is_set(), sampler.abort_reason
        save_run(os.path.join(outroot, cell), meta, results, sampler)
        dec = [1e3 * (r["tok_t"][-1] - r["tok_t"][0]) / max(1, len(r["tok_t"]) - 1) for r in results if not r["error"] and len(r["tok_t"]) > 1]
        print(f"[{cell}] rho_pred={c['rho_pred']:.2f} n={len(results)} dec_ms={[round(x,1) for x in dec]} "
              f"abort={meta['aborted']} {meta['abort_reason']}", flush=True)
    print("OUT", outroot)


if __name__ == "__main__":
    main()
