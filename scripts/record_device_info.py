"""Record the device and runtime facts the paper quotes (results/device_info.json)."""
import json
import os
import platform
import subprocess

import mlx.core as mx

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
info = dict(mx.device_info())
info["max_recommended_working_set_gib"] = info["max_recommended_working_set_size"] / 2**30
info["memory_gib"] = info["memory_size"] / 2**30
info["mlx"] = mx.__version__
try:
    import importlib.metadata as md
    info["mlx_lm"] = md.version("mlx-lm")
except Exception:
    pass
info["macos"] = platform.mac_ver()[0]
info["build"] = subprocess.run(["sw_vers", "-buildVersion"], capture_output=True, text=True).stdout.strip()
try:
    info["llama_cpp"] = subprocess.run(["llama-server", "--version"], capture_output=True, text=True).stderr.strip().splitlines()[0]
except Exception:
    info["llama_cpp"] = None
json.dump(info, open(os.path.join(ROOT, "results", "device_info.json"), "w"), indent=1)
print(json.dumps(info, indent=1))
