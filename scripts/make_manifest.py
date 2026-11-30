"""Checksum manifest of every result artifact, so a reader can verify the archive is the one the paper used."""
import hashlib, json, os, subprocess, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SKIP = {".venv", "models", "__pycache__", ".pytest_cache", "tmp", "data"}
rows = []
for base in ("results", "umsched", "experiments", "analysis", "scripts", "tests", "paper"):
    for dp, dns, fns in os.walk(os.path.join(ROOT, base)):
        dns[:] = [d for d in dns if d not in SKIP]
        for fn in sorted(fns):
            if fn.endswith((".pyc", ".aux", ".log", ".out", ".bbl", ".blg")):
                continue
            p = os.path.join(dp, fn)
            if os.path.relpath(p, ROOT) == os.path.join("results", "MANIFEST.json"):   # a manifest cannot list its own hash
                continue
            h = hashlib.sha256(open(p, "rb").read()).hexdigest()
            rows.append(dict(path=os.path.relpath(p, ROOT), bytes=os.path.getsize(p), sha256=h))
env = {}
try:
    env["mlx"] = subprocess.run([os.path.join(ROOT, ".venv/bin/python"), "-c", "import mlx.core as mx, mlx_lm; print(mx.__version__, mlx_lm.__version__)"],
                                capture_output=True, text=True).stdout.strip()
except Exception:
    pass
_di = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "results", "device_info.json")
if os.path.exists(_di):          # the OS the experiments ran on (recorded then), not the OS this script runs on today
    _d = json.load(open(_di)); env["macos"], env["build"] = _d["macos"], _d["build"]
env["revision_runs"] = "macOS 27.2.1 (26B131): Amendments 27-52 and 55; original runs: the build above; Amendment 53 on an M2 Mac (macOS 15.6.1) and Amendment 54 on an RTX 3090 Ti (Linux), see results/second_device_m2 and results/gpu3090ti"
env["manifest_built_on_macos"] = subprocess.run(["sw_vers", "-productVersion"], capture_output=True, text=True).stdout.strip()
env["hw"] = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip()
env["ram_bytes"] = subprocess.run(["sysctl", "-n", "hw.memsize"], capture_output=True, text=True).stdout.strip()
out = os.path.join(ROOT, "results", "MANIFEST.json")
json.dump(dict(environment=env, n_files=len(rows), files=rows), open(out, "w"), indent=1)
print(f"{len(rows)} files hashed -> {out}")
print(env)
