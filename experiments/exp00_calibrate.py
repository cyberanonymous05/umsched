"""Exp 00 -- isolated per-model calibration (one model resident, no ballast).

Measures prefill tokens/s, decode ms/token and workspace (peak - weights - analytic KV) so that
SLOs scale with prompt length and the footprint predictor is calibrated, not guessed.
Writes results/calibration.json, read by umsched.policies when present.
"""
from __future__ import annotations

import json
import os
import time

import numpy as np

from umsched import sysmon
from umsched.models import STACK
from umsched.runner import Stack, run_trace
from umsched.worker import Request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CTXS = [512, 2048, 6144, 12288]


def main() -> None:
    out: dict = {"measured_at": time.strftime("%Y-%m-%d %H:%M:%S"), "models": {}}
    for key in STACK:
        sampler = sysmon.Sampler(hz=2, swap_cap_bytes=3 << 30).start()
        st = Stack([key])
        ok = st.start()
        rows = []
        if ok:
            weights_gb = st.load_info[key]["active_gb"]
            for ctx in CTXS:
                for rep in range(2):
                    r = Request(rid=0, model=key, n_prompt=ctx, n_gen=48, corpus_off=rep * 50_000, t_arrival=0.0)
                    res = run_trace(st, [r], sampler, hard_timeout_s=300)
                    if not res or res[0]["error"]:
                        continue
                    x = res[0]
                    tt = np.array(x["tok_t"])
                    kv_gb = (ctx + 48) * STACK[key].kv_bytes_per_token(16) / 2**30
                    rows.append(dict(ctx=ctx, rep=rep, ttft_s=x["t_first"] - x["t_arrival"],
                                     prefill_tps=ctx / (x["t_first"] - x["t_arrival"]),
                                     dec_ms=1e3 * float(np.mean(np.diff(tt))), peak_gb=x["peak_gb"],
                                     workspace_gb=x["peak_gb"] - weights_gb - kv_gb))
            st.stop()
        sampler.stop()
        if rows:
            out["models"][key] = dict(
                weights_gb=weights_gb,
                prefill_tps=float(np.median([r["prefill_tps"] for r in rows if r["rep"] == 1])),
                dec_ms_at_ctx={str(c): float(np.median([r["dec_ms"] for r in rows if r["ctx"] == c])) for c in CTXS},
                workspace_gb=float(max(0.0, np.median([r["workspace_gb"] for r in rows]))),
                raw=rows)
            m = out["models"][key]
            print(f"{key:10s} weights={m['weights_gb']:.2f}GB prefill={m['prefill_tps']:.0f} tok/s "
                  f"dec_ms={m['dec_ms_at_ctx']} workspace={m['workspace_gb']:.2f}GB", flush=True)
        time.sleep(5)
    json.dump(out, open(os.path.join(ROOT, "results", "calibration.json"), "w"), indent=1)
    print("wrote results/calibration.json")


if __name__ == "__main__":
    main()
