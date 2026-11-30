"""Exp 29 -- sustained thermal load (PREREGISTRATION Amendment 55). NO ballast, no memory pressure. The user switches nothing.
  python -m experiments.exp29_thermal            (run under scripts/guarded_run.py 13 and caffeinate; see scripts/pipeline_revision9.sh)
All four models resident in one process, cycled back to back (2K-token prompt, 128 tokens each).
Phase A 300 s models only; phase B up to 2700 s models + one busy loop per CPU core (nice +10); phase C 300 s models only.
Stop rules: phase B ends at thermal level 3 at once or after 180 s at level 2; the run stops if not on AC power, if low-power mode turns on, or at any request error.
Writes results/exp29_thermal.json (rewritten after every cycle)."""
import importlib, json, os, subprocess, sys, threading, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = os.path.join(ROOT, "results"); sys.path.insert(0, ROOT)
from umsched import sysmon
from umsched.membw import MemBW, cf
from umsched.socpower import Soc

A_SECS, B_MAX, C_SECS, HEAVY_MAX = 300.0, 2700.0, 300.0, 180.0
# busy loop: exits when its parent is gone or after 3300 s, whichever comes first
LOOP = ("import os,time\n"
        "pp=os.getppid(); os.nice(10); t0=time.time(); n=0\n"
        "while True:\n"
        "    n+=1\n"
        "    if n%5000000==0 and (os.getppid()!=pp or time.time()-t0>3300): break\n")


def main():
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache
    from umsched.models import STACK
    from umsched.runner import CORPUS
    gen = importlib.import_module("mlx_lm.generate"); f = os.path.join(R, "exp29_thermal.json")
    if os.path.exists(f): print("refusing to overwrite", f); sys.exit(5)
    p = sysmon.power_state()
    if p["source"] != "AC Power" or p["lowpowermode"] != 0: print("STOP power state", p, flush=True); sys.exit(6)
    text = open(CORPUS).read()[:400_000]; M = {}
    for k, s in STACK.items():
        m, t = load(s.resolve()); M[k] = (m, t, t.encode(text)[:2048], list(getattr(t, "eos_token_ids", []) or []))
    for k, (m, t, ids, eos) in M.items():
        for _ in gen.stream_generate(m, t, ids[:256], max_tokens=4, prompt_cache=make_prompt_cache(m)): pass
    mx.clear_cache()
    st = dict(power=[], stop=None, level=0)

    def poll():
        while st["stop"] is None:
            q = sysmon.power_state(); lv = sysmon.notify_state(); st["level"] = lv
            st["power"].append(dict(t=time.time(), thermal=lv, ns=sysmon.ns_thermal_state(), **q))
            if q["source"] != "AC Power" or q["lowpowermode"] != 0: st["stop"] = "power state " + json.dumps(q); print("STOP", st["stop"], flush=True)
            if lv >= 3 or st["stop"] is not None:           # do not wait for the end of a model cycle
                for z in st.get("loops", []):
                    if z.poll() is None: z.terminate()
            time.sleep(1)

    th = threading.Thread(target=poll, daemon=True); th.start()
    so = Soc(); bw = MemBW(); t0 = time.time(); rows, err, act, phases, loops = [], [], [], [], []
    act.append(dict(t=time.time(), when="start", active_gb=mx.get_active_memory() / 2**30))

    def save(done=False):
        json.dump(dict(t0=t0, rows=rows, errors=err, active=act, phases=phases, power=st["power"], stop=st["stop"], ncpu=os.cpu_count(),
                       build=sysmon.os_build(), limits=dict(A=A_SECS, B_max=B_MAX, C=C_SECS, heavy_max=HEAVY_MAX), complete=done), open(f, "w"))

    def cycle(phase):
        for k, (m, t, ids, eos) in M.items():
            def ban(tokens, logits):
                if eos: logits[:, eos] = -mx.inf
                return logits
            u = time.time(); lv0 = st["level"]; ga, ba = so.sample(), bw.sample(); a = time.perf_counter(); tt = None; n = 0; tok = []
            try:
                for _ in gen.stream_generate(m, t, ids, max_tokens=128, logits_processors=[ban], prompt_cache=make_prompt_cache(m)):
                    z = time.perf_counter() - a
                    if tt is None: tt = z
                    tok.append(round(z, 5)); n += 1
            except Exception as e:
                err.append(dict(t=time.time(), model=k, error=repr(e))); st["stop"] = "request error"; return
            z = time.perf_counter() - a; gb, bb = so.sample(), bw.sample(); g = so.stats(ga, gb); so.release(gb); b = bw.stats(ba, bb)["AMCC RD+WR"]["mean"]; cf.CFRelease(bb)
            rows.append(dict(phase=phase, t_start=u, t_end=time.time(), model=k, level_start=lv0, level_end=st["level"], ttft=tt, decode_tps=(n - 1) / (z - tt), n=n,
                             gpu_j=g["gpu_j"], gpu_w=g["gpu_w"], pmean=g["pmean"], ppm=g["ppm"], bw=b, tok=tok))

    def run_phase(name, secs, on_tick=None):
        ph = dict(name=name, t_start=time.time()); phases.append(ph); print("PHASE", name, "start", flush=True)
        while st["stop"] is None and time.time() - ph["t_start"] < secs:
            cycle(name); save()
            if on_tick and on_tick(): break
        ph["t_end"] = time.time(); save()

    try:
        run_phase("A", A_SECS)
        if st["stop"] is None:
            loops[:] = [subprocess.Popen([sys.executable, "-c", LOOP]) for _ in range(os.cpu_count() or 8)]; st["loops"] = loops
            heavy = dict(since=None, why=None)

            def tick():
                lv = st["level"]
                if lv >= 3: heavy["why"] = "level 3"; return True
                if lv >= 2:
                    heavy["since"] = heavy["since"] or time.time()
                    if time.time() - heavy["since"] > HEAVY_MAX: heavy["why"] = "180 s at level 2"; return True
                else: heavy["since"] = None
                return False
            run_phase("B", B_MAX, tick)
            phases[-1]["ended_by"] = heavy["why"] or ("stop: " + st["stop"] if st["stop"] else "time")
            for q in loops: q.terminate()
            for q in loops: q.wait(10)
            phases[-1]["loops_stopped"] = time.time(); print("busy loops stopped", phases[-1]["ended_by"], flush=True)
        if st["stop"] is None:
            run_phase("C", C_SECS)
    finally:
        for q in loops:
            if q.poll() is None: q.kill()
        mx.clear_cache(); act.append(dict(t=time.time(), when="end", active_gb=mx.get_active_memory() / 2**30))
        stop = st["stop"]; st["stop"] = stop or "done"; th.join(3); st["stop"] = stop; save(done=True)
        print("OUT exp29 rows", len(rows), "errors", len(err), "stop", stop, "max level", max([x["thermal"] for x in st["power"]] or [-1]), flush=True)


if __name__ == "__main__":
    main()
