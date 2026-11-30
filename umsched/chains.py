"""Closed-loop request chains (reviewer round, Nov 2026): router -> extractor -> summarizer -> reasoner, each step released when the previous one completes.

build_chains() pairs the i-th request of four role-specific Azure-derived traces into chain i (prompt/generation lengths and arrival of the first step come from the traces).
run_chain_policy() is run_trace_policy with dependency release: a step enters its queue when its parent has finished; if a parent errors or is shed, the rest of the chain
is recorded as error "chain_broken".
"""
from __future__ import annotations

import time
from collections import deque
from dataclasses import asdict

from . import sysmon
from .policies import Policy, State
from .runner import Stack
from .worker import Request, Result
from .workload import make_trace_azure

ORDER = ["router", "extractor", "summarizer", "reasoner"]


def build_chains(kind: str, chain_rate: float, dur: float, seed: int, models=ORDER):
    per = [make_trace_azure(kind, chain_rate, dur, seed * 10 + j, models=[m]) for j, m in enumerate(models)]
    n = min(len(p) for p in per)
    firsts, children, chain_of = [], {}, {}
    for i in range(n):
        steps = []
        for j, m in enumerate(models):
            r = per[j][i]
            steps.append(Request(rid=i * 10 + j, model=m, n_prompt=r.n_prompt, n_gen=r.n_gen, corpus_off=r.corpus_off, t_arrival=per[0][i].t_arrival if j == 0 else 0.0))
        firsts.append(steps[0])
        for a, b in zip(steps, steps[1:]):
            children[a.rid] = b
        for s in steps:
            chain_of[s.rid] = i
    return firsts, children, chain_of


def run_chain_policy(stack: Stack, firsts, children, sampler, policy: Policy, hard_timeout_s: float = 900, tick_s: float = 0.02):
    t_base = time.monotonic()
    pending = sorted(firsts, key=lambda r: r.t_arrival)
    n_total = len(firsts) + len(children)
    queues = {k: deque() for k in stack.keys}
    inflight = {k: None for k in stack.keys}
    first_seen, kv_bits_of, resident, transitioning, results = set(), {}, set(stack.resident), set(), []
    i = 0

    def fail_descendants(rid, now):
        while rid in children:
            c = children[rid]
            results.append(asdict(Result(rid=c.rid, model=c.model, n_prompt=c.n_prompt, t_arrival=now, t_end=now, error="chain_broken")))
            rid = c.rid

    while len(results) < n_total:
        now = time.monotonic()
        while i < len(pending) and t_base + pending[i].t_arrival <= now:
            r = pending[i]; r.t_arrival = t_base + r.t_arrival; queues[r.model].append(r); i += 1
        while True:
            try:
                msg = stack.res_q.get_nowait()
            except Exception:
                break
            if msg[0] == "first":
                first_seen.add(msg[1])
            elif msg[0] == "result":
                res = msg[1]; inflight[res.model] = None; results.append(asdict(res))
                if res.error:
                    fail_descendants(res.rid, now)
                elif res.rid in children:
                    c = children[res.rid]; c.t_arrival = time.monotonic(); queues[c.model].append(c)
            elif msg[0] in ("loaded", "unloaded"):
                transitioning.discard(msg[1]); (resident.add if msg[0] == "loaded" else resident.discard)(msg[1])
            elif msg[0] == "fatal":
                sampler.abort_reason = f"worker fatal: {msg[1]}"; sampler.abort.set()
        s = sampler.samples[-1] if sampler.samples else sysmon.take_sample()
        ref = sampler.samples[max(0, len(sampler.samples) - 9)] if sampler.samples else s
        dt = max(1e-3, s.t - ref.t)
        st = State(now=now, queues={k: list(q) for k, q in queues.items()}, inflight=dict(inflight), first_seen=first_seen, avail=float(s.avail),
                   pressure=s.pressure, swapout_rate=(s.swapouts - ref.swapouts) / dt, kv_bits_of=kv_bits_of, resident=set(resident),
                   transitioning=set(transitioning), wired=float(s.wired))
        for act, m in policy.control(st):
            if m in transitioning:
                continue
            if act == "load" and m not in resident:
                transitioning.add(m); stack.req_q[m].put(("load",))
            elif act == "unload" and m in resident and inflight[m] is None:
                transitioning.add(m); stack.req_q[m].put(("unload",))
        st.resident, st.transitioning = set(resident), set(transitioning)
        for r in policy.shed(st):
            if r in queues[r.model]:
                queues[r.model].remove(r)
                results.append(asdict(Result(rid=r.rid, model=r.model, n_prompt=r.n_prompt, t_arrival=r.t_arrival, t_end=now, error="shed")))
                fail_descendants(r.rid, now)
        st.queues = {k: list(q) for k, q in queues.items()}
        for r in policy.select(st):
            if inflight[r.model] is None and queues[r.model] and queues[r.model][0] is r:
                queues[r.model].popleft(); inflight[r.model] = r
                kv_bits_of.setdefault(r.rid, r.kv_bits or 16)
                stack.submit(r)
        if sampler.abort.is_set() or now - t_base > hard_timeout_s:
            break
        dead = [k for k, p in stack.procs.items() if not p.is_alive()]
        if dead:
            sampler.abort_reason = f"worker died: {dead}"; sampler.abort.set(); break
        time.sleep(tick_s)
    return results
