"""Exp 13 -- cross-runtime check in llama.cpp (PREREGISTRATION Amendment 15). No ballast, one model at a time.

(a) Is the 8-bit-KV peak penalty specific to a non-fused quantized attention path?  (b) Is execution-time wiring (F42) MLX-specific?
For each model and configuration (flash attention on/off, KV f16/q8_0, micro-batch 512/2048) a fresh llama-server is started,
its reported buffer sizes are parsed, and two 8,192-token requests (prompt caching off, 32 new tokens) are timed while system
wired memory is sampled every 50 ms. A watchdog kills the server if wired memory exceeds KILL_WIRED_GIB.
Writes results/raw/exp13_llamacpp/<model>_<config>.json and results/exp13_llamacpp.csv.
"""
from __future__ import annotations

import json
import os
import random
import re
import statistics
import subprocess
import sys
import threading
import time
import urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from umsched import sysmon  # noqa: E402

GGUF = {"reasoner": "models/gguf/Qwen3-4B-Q4_K_M.gguf", "router": "models/gguf/Qwen3-0.6B-Q8_0.gguf",
        "extractor": "models/gguf/Llama-3.2-1B-Instruct-Q4_K_M.gguf"}          # extractor: Amendment 15b substitute for Qwen3-4B
HEADS = {"reasoner": 32, "router": 16, "extractor": 32}
CONFIGS = [("on", "f16", 512), ("on", "f16", 2048), ("on", "q8_0", 512), ("on", "q8_0", 2048),
           ("off", "f16", 512), ("off", "f16", 2048), ("off", "q8_0", 512)]   # the last is expected to be refused
CTX, GEN, NCTX, PORT, REQS = 8192, 32, 8320, 8093, 2
GIB = float(1 << 30)
GATE_GIB, KILL_WIRED_GIB = 12.0, 12.5
OUT = os.path.join(ROOT, "results", "raw", "exp13_llamacpp")
CORPUS_CHARS = 400_000


def http(path: str, payload: dict | None = None, timeout: float = 600):
    req = urllib.request.Request(f"http://127.0.0.1:{PORT}{path}", data=None if payload is None else json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read() or b"{}")


def predicted_wired_gib(model: str, fa: str, kv: str, ub: int) -> float:
    w = os.path.getsize(os.path.join(ROOT, GGUF[model])) / GIB
    kv_gib = {"reasoner": 1.21, "router": 0.90, "extractor": 0.26}[model] * (0.53 if kv == "q8_0" else 1.0)   # 8,448 cells, f16
    comp = 2 * HEADS[model] * ub * NCTX * 4 / GIB if fa == "off" else 0.5                      # materialised scores (+ copy) without FA
    return sysmon.vm_stat().get("wired", 0) / GIB + w + kv_gib + comp + 1.0


class Sampler:
    def __init__(self, proc_holder: dict):
        self.samples, self._stop, self.killed, self.ph = [], threading.Event(), False, proc_holder
        self._t = threading.Thread(target=self._loop, daemon=True)

    def _loop(self):
        while not self._stop.is_set():
            try:
                w = sysmon.vm_stat().get("wired", 0)
                self.samples.append((time.perf_counter(), w))
                if w / GIB > KILL_WIRED_GIB and self.ph.get("p") is not None:
                    self.ph["p"].kill(); self.killed = True
            except Exception:
                pass
            time.sleep(0.05)

    def start(self):
        self._t.start(); return self

    def stop(self):
        self._stop.set(); self._t.join(timeout=2)


def parse_buffers(log: str) -> dict:
    out = {}
    for kind, pat in (("model", r"(\S+?)(?:_Mapped)? model buffer size =\s+([\d.]+) MiB"),
                      ("kv", r"(\S+) KV buffer size =\s+([\d.]+) MiB"),
                      ("compute", r"(\S+) compute buffer size =\s+([\d.]+) MiB")):
        for dev, mib in re.findall(pat, log):
            out[f"{kind}_{dev.strip(':')}_mib"] = out.get(f"{kind}_{dev.strip(':')}_mib", 0.0) + float(mib)
    return out


def window(samples, t0, t1):
    return [w for t, w in samples if t0 <= t <= t1]


def run_config(model: str, fa: str, kv: str, ub: int, text: str) -> dict:
    tag = f"{model}_fa{fa}_{kv}_ub{ub}"
    logp = os.path.join(OUT, tag + ".log")
    holder: dict = {"p": None}
    s = Sampler(holder).start()
    time.sleep(1.5)
    marks = {"start": time.perf_counter()}
    cmd = ["llama-server", "-m", os.path.join(ROOT, GGUF[model]), "-c", str(NCTX), "-b", str(ub), "-ub", str(ub), "-fa", fa,
           "-ctk", kv, "-ctv", kv, "-ngl", "999", "-np", "1", "--port", str(PORT), "--no-webui", "-lv", "4"]
    rec = dict(model=model, fa=fa, kv=kv, ub=ub, cmd=" ".join(cmd))
    with open(logp, "w") as lf:
        p = subprocess.Popen(cmd, stdout=lf, stderr=subprocess.STDOUT, cwd=ROOT)
        holder["p"] = p
        ready = False
        for _ in range(600):
            if p.poll() is not None:
                break
            try:
                if http("/health", timeout=2).get("status") == "ok":
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(0.25)
        rec["started"] = ready
        if ready:
            marks["loaded"] = time.perf_counter()
            time.sleep(2.0)
            marks["idle_end"] = time.perf_counter()
            ids = http("/tokenize", {"content": text, "add_special": False})["tokens"][:CTX]
            rec["prompt_tokens_sent"] = len(ids)
            reqs = []
            for i in range(REQS):
                t0 = time.perf_counter()
                r = http("/completion", {"prompt": ids, "n_predict": GEN, "cache_prompt": False, "ignore_eos": True,
                                         "temperature": 0.0, "stream": False})
                t1 = time.perf_counter()
                tm = r.get("timings", {})
                reqs.append(dict(t0=t0, t1=t1, prompt_n=tm.get("prompt_n"), prompt_ms=tm.get("prompt_ms"),
                                 predicted_n=tm.get("predicted_n"), predicted_ms=tm.get("predicted_ms")))
                time.sleep(5.0)
                reqs[-1]["after"] = time.perf_counter()
            rec["requests"] = reqs
        if p.poll() is None:
            p.terminate()
            try:
                p.wait(timeout=20)
            except subprocess.TimeoutExpired:
                p.kill()
        rec["returncode"] = p.returncode
    time.sleep(2.0)
    marks["exited"] = time.perf_counter()
    s.stop()
    log = open(logp, errors="ignore").read()
    rec.update(parse_buffers(log), killed_by_watchdog=s.killed, marks=marks)
    rec["refused"] = (not rec["started"]) and bool(re.search(r"flash.?attn|flash attention|V cache quantization", log, re.I))
    rec["error_tail"] = "" if rec["started"] else "\n".join(log.strip().splitlines()[-6:])
    sm = s.samples
    base = statistics.median(window(sm, marks["start"] - 1.5, marks["start"])) if window(sm, marks["start"] - 1.5, marks["start"]) else float("nan")
    rec["wired_base_gib"] = base / GIB
    if rec["started"]:
        rec["d_wired_idle_gib"] = (statistics.median(window(sm, marks["loaded"] + 0.5, marks["idle_end"])) - base) / GIB
        rec["d_wired_req_peak_gib"] = (max(max(window(sm, q["t0"], q["t1"])) for q in rec["requests"]) - base) / GIB
        rec["d_wired_after_req_gib"] = (statistics.median(window(sm, rec["requests"][-1]["after"] - 2.0, rec["requests"][-1]["after"])) - base) / GIB
    rec["d_wired_after_exit_gib"] = (statistics.median(window(sm, marks["exited"] - 1.0, marks["exited"])) - base) / GIB
    rec["samples"] = sm
    json.dump(rec, open(os.path.join(OUT, tag + ".json"), "w"))
    return rec


def main() -> None:
    import argparse
    import pandas as pd
    from umsched.runner import CORPUS
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="router,reasoner")
    models = [m for m in ap.parse_args().models.split(",") if m]
    os.makedirs(OUT, exist_ok=True)
    text = open(CORPUS).read()[:CORPUS_CHARS]
    ver = subprocess.run(["llama-server", "--version"], capture_output=True, text=True)
    open(os.path.join(OUT, "version.txt"), "w").write(ver.stdout + ver.stderr)
    cells = [(m, *c) for m in models for c in CONFIGS]
    random.Random(0).shuffle(cells)
    rows = []
    for m, fa, kv, ub in cells:
        pw = predicted_wired_gib(m, fa, kv, ub)
        if pw > GATE_GIB:
            print(f"SAFETY REFUSED {m} fa={fa} {kv} ub={ub}: predicted wired {pw:.1f} GiB > {GATE_GIB}", flush=True)
            continue
        if sysmon.pressure_level() >= 2:
            time.sleep(30)
        r = run_config(m, fa, kv, ub, text)
        row = {k: v for k, v in r.items() if k not in ("samples", "requests", "marks", "cmd")}
        if r.get("requests"):
            q = r["requests"]
            row.update(ttft_s=statistics.mean(x["prompt_ms"] for x in q) / 1e3,
                       decode_ms=statistics.mean(x["predicted_ms"] / max(1, x["predicted_n"]) for x in q),
                       prompt_n=q[0]["prompt_n"])
        rows.append(row)
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in row.items() if k != "error_tail"}, flush=True)
        if r.get("error_tail"):
            print("   log tail:", r["error_tail"].replace("\n", " | ")[:400], flush=True)
    out = os.path.join(ROOT, "results", "exp13_llamacpp.csv")
    old = pd.read_csv(out) if os.path.exists(out) else pd.DataFrame()
    new = pd.DataFrame(rows)
    if len(old):                                   # runs are per model; keep other models' rows
        old = old[~old.model.isin(models)]
    pd.concat([old, new], ignore_index=True).to_csv(out, index=False)
    print("OUT", out)


if __name__ == "__main__":
    main()
