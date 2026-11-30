"""Download the four-model agentic stack into the HF cache (resumable, retried)."""
import sys
import time

from huggingface_hub import snapshot_download

MODELS = [
    "mlx-community/Qwen3-0.6B-4bit",
    "mlx-community/Llama-3.2-1B-Instruct-4bit",
    "mlx-community/Qwen3-1.7B-4bit",
    "mlx-community/Qwen3-4B-4bit",
]

for m in MODELS:
    for attempt in range(6):
        try:
            p = snapshot_download(m, etag_timeout=20)
            print("ok", m, p, flush=True)
            break
        except Exception as e:
            print("retry", m, attempt, type(e).__name__, str(e)[:120], flush=True)
            time.sleep(3)
    else:
        sys.exit(f"failed {m}")
