"""Exp 05 -- does the prefill chunk size control peak workspace memory (and what does it cost)?"""
import json, os, sys, time
import numpy as np
from umsched import sysmon
from umsched.models import STACK
from umsched.runner import Stack, run_trace
from umsched.worker import Request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    out = {}
    for key, ctx in (("router", 6144), ("reasoner", 6144)):
        sampler = sysmon.Sampler(hz=2, swap_cap_bytes=3 << 30).start()
        st = Stack([key]); assert st.start()
        w = st.load_info[key]["active_gb"]
        rows = []
        for step in (2048, 1024, 512, 256, 128):
            for rep in range(2):
                r = Request(rid=0, model=key, n_prompt=ctx, n_gen=16, corpus_off=rep * 40_000, prefill_step=step)
                res = run_trace(st, [r], sampler, hard_timeout_s=300)
                x = res[0]
                kv = (ctx + 16) * STACK[key].kv_bytes_per_token(16) / 2**30
                rows.append(dict(step=step, rep=rep, ttft_s=x["t_first"] - x["t_arrival"], peak_gb=x["peak_gb"],
                                 workspace_gb=x["peak_gb"] - w - kv))
            g = [r for r in rows if r["step"] == step and r["rep"] == 1]
            print(f"{key:9s} step={step:5d} ttft={g[0]['ttft_s']:.2f}s peak={g[0]['peak_gb']:.2f}GB workspace={g[0]['workspace_gb']:.2f}GB", flush=True)
        st.stop(); sampler.stop(); out[key] = rows; time.sleep(3)
    json.dump(out, open(os.path.join(ROOT, "results", "exp05_prefill_step.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
