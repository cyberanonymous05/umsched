"""Exp 28 -- low-power mode (PREREGISTRATION Amendment 52). NO ballast, no memory pressure. The mode is switched by the user, never by this script.
  stage L|N : python -m experiments.exp28_lowpower stage lpm 1      (or: stage normal 0)
  switch   : python -m experiments.exp28_lowpower switch            (start with the mode on; ends 5 minutes after the user switches it off)
Run under scripts/guarded_run.py 13 and caffeinate. Writes results/exp28_{lpm,normal}.json, exp28_switch.json, exp28_{bw,gpu}_{label}_s*.csv, raw/exp28_trace_{label}."""
import json, os, subprocess, sys, time
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = os.path.join(ROOT, "results"); sys.path.insert(0, ROOT)
from umsched import sysmon
from umsched.membw import MemBW
from umsched.socpower import Soc
from experiments.exp27_membw import validate

CHILD = """import importlib,sys,time,json
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache
sys.path.insert(0,%r)
from umsched.models import STACK
from umsched.runner import CORPUS
from umsched.membw import MemBW,cf
from umsched.socpower import Soc
gen=importlib.import_module('mlx_lm.generate'); key,secs,own=sys.argv[1],float(sys.argv[2]),sys.argv[3]=='1'
m,t=load(STACK[key].resolve()); ids=t.encode(open(CORPUS).read()[:400_000])[:2048]; eos=list(getattr(t,'eos_token_ids',[]) or [])
def ban(x,lg):
    if eos: lg[:,eos]=-mx.inf
    return lg
for _ in gen.stream_generate(m,t,ids,max_tokens=16,logits_processors=[ban],prompt_cache=make_prompt_cache(m)): pass
print('READY',flush=True); sys.stdin.readline(); bw=MemBW() if own else None; so=Soc() if own else None; t0=time.time(); out=[]
while time.time()-t0<secs:
    mx.reset_peak_memory()
    a=bw.sample() if own else None; ga=so.sample() if own else None; s=time.perf_counter(); first=None; n=0; pf=dc=gp=gd=None
    for _ in gen.stream_generate(m,t,ids,max_tokens=128,logits_processors=[ban],prompt_cache=make_prompt_cache(m)):
        if first is None:
            first=time.perf_counter()
            if own: b=bw.sample(); gb=so.sample()
        n+=1
    e=time.perf_counter()
    if own: c=bw.sample(); gc=so.sample(); pf=bw.stats(a,b); dc=bw.stats(b,c); cf.CFRelease(c); gp=so.stats(ga,gb); gd=so.stats(gb,gc); so.release(gc)
    out.append(dict(model=key,ttft=first-s,decode_tps=(n-1)/(e-first),prefill_tps=len(ids)/(first-s),n=n,peak_gb=mx.get_peak_memory()/2**30,active_gb=mx.get_active_memory()/2**30,prefill_bw=pf,decode_bw=dc,prefill_gpu=gp,decode_gpu=gd,t=time.time()))
print(json.dumps(out),flush=True)""" % ROOT


def spawn(key, secs, own):
    return subprocess.Popen([sys.executable, "-c", CHILD, key, str(secs), "1" if own else "0"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, cwd=ROOT)


def check(expect, log):
    p = sysmon.power_state(); log.append(dict(t=time.time(), **p, thermal=sysmon.notify_state()))
    if p["source"] != "AC Power" or p["lowpowermode"] != expect: print("STOP power state", p, flush=True); sys.exit(6)


def stage(label, expect, secs=40.0, rounds=3, seeds=(11, 12, 13, 14, 15)):
    out = dict(label=label, expect=expect, power=[], build=sysmon.os_build(), t0=time.time(), isolated=[], concurrent=[], complete=False); f = os.path.join(R, f"exp28_{label}.json")
    if os.path.exists(f): print("refusing to overwrite", f); sys.exit(5)
    save = lambda: json.dump(out, open(f, "w")); ck = lambda: check(expect, out["power"])
    ck(); out["validation"] = validate(); save(); m, so = MemBW(), Soc()
    for r in range(rounds):
        order = ["router", "extractor", "summarizer", "reasoner"]; order = order[r % 4:] + order[:r % 4]
        for k in order:
            ck(); p = spawn(k, secs, True); p.stdout.readline(); p.stdin.write("\n"); p.stdin.flush(); out["isolated"].append(dict(round=r, model=k, reqs=json.loads(p.communicate()[0].strip().splitlines()[-1]))); ck(); time.sleep(8); print("isolated", r, k, flush=True)
        ps = {k: spawn(k, secs * 1.5, False) for k in order}; [p.stdout.readline() for p in ps.values()]; time.sleep(2)
        for p in ps.values(): p.stdin.write("\n"); p.stdin.flush()
        time.sleep(5); s0, g0, t0, ser = m.sample(), so.sample(), time.time(), []
        while time.time() - t0 < secs * 1.5 - 8:
            time.sleep(1); s1, g1 = m.sample(), so.sample(); ser.append(dict(**m.stats(s0, s1)["AMCC RD+WR"], gpu=so.stats(g0, g1))); s0, g0 = s1, g1
        out["concurrent"].append(dict(round=r, series=ser, reqs={k: json.loads(p.communicate()[0].strip().splitlines()[-1]) for k, p in ps.items()})); ck(); save(); time.sleep(15); print("concurrent", r, flush=True)
    for s in seeds:
        ck(); lg = [subprocess.Popen([sys.executable, "-m", f"umsched.{mod}", os.path.join(R, f"exp28_{nm}_{label}_s{s}.csv"), "1"], cwd=ROOT) for mod, nm in (("membw", "bw"), ("socpower", "gpu"))]
        rc = subprocess.run([sys.executable, "-m", "experiments.exp03_policies", "--policies", "unmanaged", "--trace", "azure_conv", "--rate", "0.6", "--load", "1", "--ballast", "0", "--seeds", str(s), "--dur", "90", "--cooldown", "15", "--swap-cap-gib", "10", "--wired-abort-gib", "13", "--out", f"exp28_trace_{label}"], cwd=ROOT, check=False).returncode
        for p in lg: p.terminate(); p.wait()
        ck(); print("trace", s, "rc", rc, flush=True)
        if rc: break
    out["complete"] = True; out["t1"] = time.time(); save(); print("OUT done", flush=True)


def switch(after=300.0, give_up=3000.0):
    """All four models resident in one process, cycled back to back; the power mode is polled by a thread once per second."""
    import importlib, threading
    import mlx.core as mx
    from mlx_lm import load
    from mlx_lm.models.cache import make_prompt_cache
    from umsched.models import STACK
    from umsched.runner import CORPUS
    gen = importlib.import_module("mlx_lm.generate"); f = os.path.join(R, "exp28_switch.json")
    if os.path.exists(f): print("refusing to overwrite", f); sys.exit(5)
    p = sysmon.power_state()
    if p["source"] != "AC Power" or p["lowpowermode"] != 1: print("STOP power state", p, flush=True); sys.exit(6)
    text = open(CORPUS).read()[:400_000]; M = {}
    for k, s in STACK.items():
        m, t = load(s.resolve()); M[k] = (m, t, t.encode(text)[:2048], list(getattr(t, "eos_token_ids", []) or []))
    for k, (m, t, ids, eos) in M.items():
        for _ in gen.stream_generate(m, t, ids[:256], max_tokens=4, prompt_cache=make_prompt_cache(m)): pass
    mx.clear_cache(); st = dict(power=[], flip=None, stop=False)

    def poll():
        while not st["stop"]:
            q = sysmon.power_state(); st["power"].append(dict(t=time.time(), thermal=sysmon.notify_state(), **q))
            if st["flip"] is None and q["lowpowermode"] == 0: st["flip"] = st["power"][-1]["t"]; print("SWITCH seen", flush=True)
            time.sleep(1)
    th = threading.Thread(target=poll, daemon=True); th.start(); so = Soc(); bw = MemBW(); t0 = time.time(); rows, err, act = [], [], []
    print("READY switch run started", flush=True)
    while True:
        now = time.time()
        if (st["flip"] and now - st["flip"] > after) or now - t0 > give_up: break
        mx.clear_cache(); act.append(dict(t=now, active_gb=mx.get_active_memory() / 2**30))
        for k, (m, t, ids, eos) in M.items():
            def ban(tokens, logits):
                if eos: logits[:, eos] = -mx.inf
                return logits
            u = time.time(); ga, ba = so.sample(), bw.sample(); a = time.perf_counter(); tt = None; n = 0; tok = []
            try:
                for _ in gen.stream_generate(m, t, ids, max_tokens=128, logits_processors=[ban], prompt_cache=make_prompt_cache(m)):
                    z = time.perf_counter() - a
                    if tt is None: tt = z
                    tok.append(round(z, 5)); n += 1
            except Exception as e: err.append(dict(t=time.time(), model=k, error=repr(e))); continue
            z = time.perf_counter() - a; gb, bb = so.sample(), bw.sample(); g = so.stats(ga, gb); so.release(gb); b = bw.stats(ba, bb)["AMCC RD+WR"]["mean"]
            rows.append(dict(t_start=u, t_end=time.time(), model=k, ttft=tt, decode_tps=(n - 1) / (z - tt), n=n, gpu_j=g["gpu_j"], gpu_w=g["gpu_w"], pmean=g["pmean"], ppm=g["ppm"], bw=b, tok=tok))
        json.dump(dict(t0=t0, flip=st["flip"], rows=rows, errors=err, active=act, power=st["power"], after=after, build=sysmon.os_build()), open(f, "w"))
    st["stop"] = True; th.join(3); json.dump(dict(t0=t0, flip=st["flip"], rows=rows, errors=err, active=act, power=st["power"], after=after, build=sysmon.os_build(), complete=True), open(f, "w")); print("OUT switch", "flip", st["flip"], "rows", len(rows), "errors", len(err), flush=True)


if __name__ == "__main__":
    if sys.argv[1] == "stage": stage(sys.argv[2], int(sys.argv[3]))
    else: switch()
