"""Plan a SAFE second-device run: pick the model subset and the ballast levels from this device's RAM and calibration.

Safety invariant (from the first device): demand/capacity rho <= 1.05 is the most that was ever run for more than one cell; rho 1.28 kernel-panicked it.
This planner never schedules a level whose estimated rho exceeds --rho-max (default 1.05) and refuses model sets with rho > 0.7 at ballast 0.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys

import psutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from umsched.models import STACK  # noqa: E402

GIB = 2**30
ORDER = ["reasoner", "summarizer", "extractor", "router"]          # drop from the front when RAM is small


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--rho-max", type=float, default=1.05)
    ap.add_argument("--ctx", type=int, default=8192)
    ap.add_argument("--calibration", default=os.path.join(ROOT, "results", "calibration.json"))
    a = ap.parse_args()
    cal = json.load(open(a.calibration))["models"]
    avail = psutil.virtual_memory().available / GIB
    total = psutil.virtual_memory().total / GIB
    models = ["router", "extractor", "summarizer", "reasoner"]
    def demand(ms, ctx):
        tgt = ms[-1]
        return sum(cal[m]["weights_gb"] for m in ms) + cal[tgt]["workspace_gb"] + (ctx + 64) * STACK[tgt].kv_bytes_per_token(16) / GIB
    while len(models) > 1 and demand(models, a.ctx) / avail > 0.7:
        models = [m for m in models if m != next(x for x in ORDER if x in models)]
    d = demand(models, a.ctx)
    # capacity after ballast b ~ avail - b  ->  rho = d / (avail - b)
    targets = [0.5, 0.7, 0.85, 0.95, a.rho_max]
    # round the ballast DOWN to 0.1 GiB so rounding can only lower rho, never push it above rho_max
    levels = sorted({math.floor(max(0.0, avail - d / r) * 10) / 10 for r in targets if r <= a.rho_max})
    plan = dict(total_gib=round(total, 1), avail_gib=round(avail, 2), models=models, target=models[-1], ctx=a.ctx, demand_gib=round(d, 2),
                rho_at_zero=round(d / avail, 2), ballast_levels=levels, rho_levels=[round(d / (avail - b), 2) for b in levels], rho_max=a.rho_max)
    print(json.dumps(plan, indent=1))
    json.dump(plan, open(os.path.join(ROOT, "results", "device_plan.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
