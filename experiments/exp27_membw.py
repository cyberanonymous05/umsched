"""Exp 27 -- memory bandwidth of isolated and concurrent decoding (PREREGISTRATION Amendment 51). NO ballast, no memory pressure. Read-only counters (umsched/membw.py).
(v) validation against CPU reads with a known byte count; (i) each model alone, (c) four models in four processes at once, both 3 interleaved rounds, fixed 2K-token prompt + 128 tokens, back to back;
(t) the 0.6 requests/s Azure trace, unmanaged, seeds 11-13, with the bandwidth logged at 1 Hz. Usage: python -m experiments.exp27_membw; run it under guarded_run.py 12 and caffeinate."""
import csv, json, os, subprocess, sys, time, argparse
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); R = os.path.join(ROOT, "results")
sys.path.insert(0, ROOT)
from umsched.membw import MemBW

CHILD = """import importlib,sys,time,json
import mlx.core as mx
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache
sys.path.insert(0,%r)
from umsched.models import STACK
from umsched.runner import CORPUS
from umsched.membw import MemBW,cf
gen=importlib.import_module('mlx_lm.generate'); key,secs,own=sys.argv[1],float(sys.argv[2]),sys.argv[3]=='1'
m,t=load(STACK[key].resolve()); ids=t.encode(open(CORPUS).read()[:400_000])[:2048]; eos=list(getattr(t,'eos_token_ids',[]) or [])
def ban(x,lg):
    if eos: lg[:,eos]=-mx.inf
    return lg
for _ in gen.stream_generate(m,t,ids,max_tokens=16,logits_processors=[ban],prompt_cache=make_prompt_cache(m)): pass
print('READY',flush=True); sys.stdin.readline(); bw=MemBW() if own else None; t0=time.time(); out=[]
while time.time()-t0<secs:
    a=bw.sample() if own else None; s=time.perf_counter(); first=None; n=0; pf=dc=None
    for _ in gen.stream_generate(m,t,ids,max_tokens=128,logits_processors=[ban],prompt_cache=make_prompt_cache(m)):
        if first is None:
            first=time.perf_counter()
            if own: b=bw.sample()
        n+=1
    e=time.perf_counter()
    if own: c=bw.sample(); pf=bw.stats(a,b); dc=bw.stats(b,c); cf.CFRelease(c)
    out.append(dict(model=key,ttft=first-s,decode_tps=(n-1)/(e-first),prefill_tps=len(ids)/(first-s),prefill_bw=pf,decode_bw=dc,t=time.time()))
print(json.dumps(out),flush=True)""" % ROOT


def spawn(key, secs, own):
    return subprocess.Popen([sys.executable, "-c", CHILD, key, str(secs), "1" if own else "0"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True, cwd=ROOT)


def validate():
    W = """import numpy as np,sys,time
a=np.random.rand(64*1024*1024)
print('R',flush=True); sys.stdin.readline(); t=time.time(); c=0; d=float(sys.argv[1])
while time.time()-t<d: a.sum(); c+=1
print(c*a.nbytes/(time.time()-t)/1e9,flush=True)"""
    m = MemBW(); a = m.sample(); time.sleep(5); idle = m.stats(a, m.sample()); rows = [dict(readers=0, true=0.0, rd=idle["AMCC RD"]["mean"], rdwr=idle["AMCC RD+WR"]["mean"], clipped=idle["AMCC RD+WR"]["clipped"])]
    for n in (1, 2, 3, 4, 6, 8):
        ps = [subprocess.Popen([sys.executable, "-c", W, "6"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True) for _ in range(n)]; [p.stdout.readline() for p in ps]; a = m.sample()
        for p in ps: p.stdin.write("\n"); p.stdin.flush()
        time.sleep(5.6); s = m.stats(a, m.sample()); rows.append(dict(readers=n, true=sum(float(p.communicate()[0].strip().splitlines()[-1]) for p in ps), rd=s["AMCC RD"]["mean"], rdwr=s["AMCC RD+WR"]["mean"], clipped=s["AMCC RD+WR"]["clipped"])); print(rows[-1], flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--secs", type=float, default=40); ap.add_argument("--rounds", type=int, default=3); ap.add_argument("--no-trace", action="store_true"); a = ap.parse_args()
    out = dict(validation=validate(), isolated=[], concurrent=[]); m = MemBW()
    for r in range(a.rounds):
        order = ["router", "extractor", "summarizer", "reasoner"]; order = order[r % 4:] + order[:r % 4]
        for k in order:
            p = spawn(k, a.secs, True); p.stdout.readline(); p.stdin.write("\n"); p.stdin.flush(); out["isolated"].append(dict(round=r, model=k, reqs=json.loads(p.communicate()[0].strip().splitlines()[-1]))); time.sleep(8); print("isolated", r, k, flush=True)
        ps = {k: spawn(k, a.secs * 1.5, False) for k in order}; [p.stdout.readline() for p in ps.values()]; time.sleep(2)
        for p in ps.values(): p.stdin.write("\n"); p.stdin.flush()
        time.sleep(5); s0, t0, ser = m.sample(), time.time(), []
        while time.time() - t0 < a.secs * 1.5 - 8:
            time.sleep(1); s1 = m.sample(); ser.append(m.stats(s0, s1)["AMCC RD+WR"]); s0 = s1
        out["concurrent"].append(dict(round=r, series=ser, reqs={k: json.loads(p.communicate()[0].strip().splitlines()[-1]) for k, p in ps.items()})); time.sleep(15); print("concurrent", r, flush=True)
        json.dump(out, open(os.path.join(R, "exp27_membw.json"), "w"))
    if not a.no_trace:
        for s in (11, 12, 13):
            lg = subprocess.Popen([sys.executable, "-m", "umsched.membw", os.path.join(R, f"exp27_trace_bw_s{s}.csv"), "1"], cwd=ROOT)
            subprocess.run([sys.executable, "-m", "experiments.exp03_policies", "--policies", "unmanaged", "--trace", "azure_conv", "--rate", "0.6", "--load", "1", "--ballast", "0", "--seeds", str(s), "--dur", "90", "--cooldown", "15", "--swap-cap-gib", "10", "--wired-abort-gib", "13", "--out", "exp27_trace"], cwd=ROOT, check=False); lg.terminate(); lg.wait()
    print("OUT done", flush=True)


if __name__ == "__main__":
    main()
