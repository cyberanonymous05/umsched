"""Orchestrator: spawn model workers, drive a request trace, collect results + host telemetry."""
from __future__ import annotations

import json
import multiprocessing as mp
import os
import platform
import time
from collections import deque
from dataclasses import asdict

from . import sysmon
from .models import STACK
from .policies import Policy, State
from .worker import Request, Result, worker_main

CORPUS = os.path.join(os.path.dirname(os.path.dirname(__file__)), "results", "data", "wikitext103_test.txt")


def env_info() -> dict:
    import mlx.core as mx
    import mlx_lm
    di = {}
    try:
        di = {k: (v if isinstance(v, (int, float, str)) else str(v)) for k, v in mx.device_info().items()}
    except Exception:
        pass
    return {
        "platform": platform.platform(), "machine": platform.machine(),
        "mlx": getattr(mx, "__version__", "?"), "mlx_lm": mlx_lm.__version__,
        "ram_bytes": __import__("psutil").virtual_memory().total, "device": di,
        "thermal_pressure_level": sysmon.notify_state(), **sysmon.os_build(), "power": sysmon.power_state(),
    }


class Stack:
    """A set of resident model workers."""

    def __init__(self, keys: list[str], cache_limit_gb: float | None = None, corpus: str = CORPUS,
                 resident: set[str] | None = None):
        self.ctx = mp.get_context("spawn")
        self.res_q = self.ctx.Queue()
        self.req_q = {k: self.ctx.Queue() for k in keys}
        self.procs = {}
        self.keys = keys
        self.resident = set(keys) if resident is None else set(resident)
        self.cache_limit_gb = cache_limit_gb
        self.corpus = corpus
        self.load_info: dict = {}
        self.error: str = ""

    def start(self, timeout: float = 600) -> bool:
        for k in self.keys:
            p = self.ctx.Process(target=worker_main, daemon=True,
                                 args=(STACK[k].resolve(), k, self.corpus, self.req_q[k], self.res_q,
                                       self.cache_limit_gb, k in self.resident))
            p.start()
            self.procs[k] = p
        ready = 0
        t0 = time.monotonic()
        while ready < len(self.keys) and time.monotonic() - t0 < timeout:
            try:
                msg = self.res_q.get(timeout=1)
            except Exception:
                continue
            if msg[0] == "ready":
                self.load_info[msg[1]] = {"load_s": msg[2], "active_gb": msg[3]}
                ready += 1
            elif msg[0] == "fatal":
                self.error = msg[2]
                return False
        return ready == len(self.keys)

    def submit(self, req: Request) -> None:
        self.req_q[req.model].put(req)

    def stop(self) -> None:
        for k, q in self.req_q.items():
            try:
                q.put(None)
            except Exception:
                pass
        for p in self.procs.values():
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()


def run_trace(stack: Stack, trace: list[Request], sampler: sysmon.Sampler,
              hard_timeout_s: float = 900) -> list[dict]:
    """Submit requests at their scheduled `t_arrival` (relative seconds from now), gather results."""
    t_base = time.monotonic()
    pending = sorted(trace, key=lambda r: r.t_arrival)
    n_total = len(pending)
    results: list[dict] = []
    i = 0
    while len(results) < n_total:
        now = time.monotonic()
        while i < n_total and t_base + pending[i].t_arrival <= now:
            r = pending[i]
            r.t_arrival = t_base + r.t_arrival
            stack.submit(r)
            i += 1
        try:
            msg = stack.res_q.get(timeout=0.05)
            if msg[0] == "result":
                results.append(asdict(msg[1]))
        except Exception:
            pass
        if sampler.abort.is_set():
            break
        if now - t_base > hard_timeout_s:
            break
        dead = [k for k, p in stack.procs.items() if not p.is_alive()]
        if dead:
            sampler.abort_reason = f"worker died: {dead}"
            sampler.abort.set()
            break
    return results


def save_run(outdir: str, meta: dict, results: list[dict], sampler: sysmon.Sampler) -> None:
    os.makedirs(outdir, exist_ok=True)
    with open(os.path.join(outdir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1, default=str)
    with open(os.path.join(outdir, "results.json"), "w") as f:
        json.dump(results, f)
    sampler.dump_csv(os.path.join(outdir, "host.csv"))


def run_trace_policy(stack: Stack, trace: list[Request], sampler: sysmon.Sampler, policy: Policy,
                     hard_timeout_s: float = 900, tick_s: float = 0.02) -> list[dict]:
    """Like run_trace, but the orchestrator owns the queues and `policy` decides dispatch order,
    admission and KV precision. Each worker still serves one request at a time."""
    t_base = time.monotonic()
    pending = sorted(trace, key=lambda r: r.t_arrival)
    n_total = len(pending)
    queues = {k: deque() for k in stack.keys}
    inflight = {k: None for k in stack.keys}
    first_seen: set[int] = set()
    kv_bits_of: dict[int, int] = {}
    resident = set(stack.resident)
    transitioning: set[str] = set()
    ctl_log: list[dict] = []
    results: list[dict] = []
    i = 0
    while len(results) < n_total:
        now = time.monotonic()
        while i < n_total and t_base + pending[i].t_arrival <= now:
            r = pending[i]
            r.t_arrival = t_base + r.t_arrival
            queues[r.model].append(r)
            i += 1
        # drain worker messages
        while True:
            try:
                msg = stack.res_q.get_nowait()
            except Exception:
                break
            if msg[0] == "first":
                first_seen.add(msg[1])
            elif msg[0] == "result":
                inflight[msg[1].model] = None
                results.append(asdict(msg[1]))
            elif msg[0] in ("loaded", "unloaded"):
                transitioning.discard(msg[1])
                (resident.add if msg[0] == "loaded" else resident.discard)(msg[1])
                ctl_log.append({"t": time.monotonic(), "ev": msg[0], "model": msg[1], "s": msg[2]})
            elif msg[0] == "fatal":
                sampler.abort_reason = f"worker fatal: {msg[1]}"
                sampler.abort.set()
        s = sampler.samples[-1] if sampler.samples else sysmon.take_sample()
        ref = sampler.samples[max(0, len(sampler.samples) - 9)] if sampler.samples else s
        dt = max(1e-3, s.t - ref.t)
        st = State(now=now, queues={k: list(q) for k, q in queues.items()}, inflight=dict(inflight),
                   first_seen=first_seen, avail=float(s.avail), pressure=s.pressure,
                   swapout_rate=(s.swapouts - ref.swapouts) / dt, kv_bits_of=kv_bits_of,
                   resident=set(resident), transitioning=set(transitioning), wired=float(s.wired))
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
                results.append(asdict(Result(rid=r.rid, model=r.model, n_prompt=r.n_prompt,
                                             t_arrival=r.t_arrival, t_end=now, error="shed")))
        st.queues = {k: list(q) for k, q in queues.items()}
        for r in policy.select(st):
            if inflight[r.model] is None and queues[r.model] and queues[r.model][0] is r:
                queues[r.model].popleft()
                inflight[r.model] = r
                kv_bits_of.setdefault(r.rid, r.kv_bits or 16)
                stack.submit(r)
        if sampler.abort.is_set() or now - t_base > hard_timeout_s:
            break
        dead = [k for k, p in stack.procs.items() if not p.is_alive()]
        if dead:
            sampler.abort_reason = f"worker died: {dead}"
            sampler.abort.set()
            break
        time.sleep(tick_s)
    stack.ctl_log = ctl_log
    return results
