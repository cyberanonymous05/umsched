"""Download the model weights the 3090 tasks need, and record the exact Hugging Face revision of each.

MLX 4-bit stack (T2-T4)  -> code/models/<name>
bf16 originals (T1)      -> code/models/hf-bf16/<short name>
All repositories are public and ungated; no token is used. Already-complete folders are skipped. Writes OUT/model_revisions.json.
usage: python -m kit_tasks.download --out OUTDIR [--only mlx|hf]
"""
from __future__ import annotations

import argparse
import json
import os

from huggingface_hub import HfApi, snapshot_download

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MLX = ["mlx-community/Qwen3-0.6B-4bit", "mlx-community/Llama-3.2-1B-Instruct-4bit", "mlx-community/Qwen3-1.7B-4bit", "mlx-community/Qwen3-4B-4bit"]
HF = {"Qwen3-8B": "Qwen/Qwen3-8B", "Qwen2.5-1.5B-Instruct": "Qwen/Qwen2.5-1.5B-Instruct", "Phi-4-mini-instruct": "microsoft/Phi-4-mini-instruct",
      "granite-3.3-2b-instruct": "ibm-granite/granite-3.3-2b-instruct", "SmolLM3-3B": "HuggingFaceTB/SmolLM3-3B"}
PATTERNS = ["*.json", "*.safetensors", "*.txt", "*.model", "*.tiktoken", "*.jinja"]


def complete(d: str) -> bool:
    return os.path.exists(os.path.join(d, "config.json")) and any(f.endswith(".safetensors") for f in os.listdir(d))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default="")
    a = ap.parse_args()
    api, revs = HfApi(), {}
    path = os.path.join(a.out, "model_revisions.json")
    if os.path.exists(path):
        revs = json.load(open(path))
    jobs = []
    if a.only in ("", "mlx"):
        jobs += [(r, os.path.join(ROOT, "models", r.split("/")[-1])) for r in MLX]
    if a.only in ("", "hf"):
        jobs += [(r, os.path.join(ROOT, "models", "hf-bf16", k)) for k, r in HF.items()]
    for repo, dest in jobs:
        sha = api.model_info(repo).sha
        if os.path.isdir(dest) and complete(dest) and revs.get(repo) == sha:
            print(f"have {repo} @ {sha}", flush=True); continue
        print(f"downloading {repo} @ {sha} -> {dest}", flush=True)
        snapshot_download(repo, revision=sha, local_dir=dest, allow_patterns=PATTERNS)
        if not complete(dest):
            raise SystemExit(f"download of {repo} is incomplete")
        revs[repo] = sha
        json.dump(revs, open(path, "w"), indent=1)
    print("ALLDONE", flush=True)


if __name__ == "__main__":
    main()
