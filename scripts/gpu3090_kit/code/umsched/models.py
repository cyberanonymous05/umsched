"""Model registry for the four-model agentic stack and analytic KV-cache sizing."""
from __future__ import annotations

import os
from dataclasses import dataclass

MODELS_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "models")


@dataclass(frozen=True)
class ModelSpec:
    key: str
    repo: str
    role: str
    layers: int
    kv_heads: int
    head_dim: int

    def resolve(self) -> str:
        """Prefer a local copy under ./models (curl-fetched), else the HF repo id."""
        local = os.path.join(MODELS_DIR, self.repo.split("/")[-1])
        return local if os.path.exists(os.path.join(local, "config.json")) else self.repo

    def kv_bytes_per_token(self, kv_bits: int = 16) -> float:
        """K and V, all layers. Quantized KV adds ~(2*16/group) overhead; ignored here."""
        return 2 * self.layers * self.kv_heads * self.head_dim * kv_bits / 8


STACK = {
    "router":    ModelSpec("router",    "mlx-community/Qwen3-0.6B-4bit",            "router",     28, 8, 128),
    "extractor": ModelSpec("extractor", "mlx-community/Llama-3.2-1B-Instruct-4bit", "extractor",  16, 8, 64),
    "summarizer": ModelSpec("summarizer", "mlx-community/Qwen3-1.7B-4bit",          "summarizer", 28, 8, 128),
    "reasoner":  ModelSpec("reasoner",  "mlx-community/Qwen3-4B-4bit",              "reasoner",   36, 8, 128),
}
