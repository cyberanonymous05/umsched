"""Independent re-implementation of the KV-precision quality experiments (PREREGISTRATION Amendment 21).

PyTorch + Transformers on a GPU, bf16 weights of the same four models, KV cache fake-quantized with umsched/fakequant.py (bit-identical to MLX's affine
quantizer). Tasks: T1 NLL (= experiments/exp04_quality.py), T2 MMLU 5-shot (= experiments/exp07_mmlu_kv.py), T3 passkey retrieval at 8K (new).
Writes results/second_platform/kvq_{nll,mmlu,passkey}.csv incrementally (one model at a time, crash-safe).

usage: python -m experiments.second_impl_kv_quality [--models Qwen3-0.6B,...] [--tasks nll,mmlu,passkey]
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time

import numpy as np
import pandas as pd
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from umsched.fakequant import fake_quant  # noqa: E402

HF = os.path.join(ROOT, "models", "hf-bf16")
OUT = os.path.join(ROOT, "results", "second_platform")
CORPUS = os.environ.get("UMSCHED_CORPUS", os.path.join(ROOT, "results", "data", "wikitext103_test.txt"))
MMLU = os.environ.get("UMSCHED_MMLU", os.path.join(ROOT, "results", "data", "mmlu"))
MODELS = ["Qwen3-0.6B", "Llama-3.2-1B-Instruct", "Qwen3-1.7B", "Qwen3-4B"]
STEP, GROUP, BITS = 2048, 64, (16, 8, 4)


class QuantCache(DynamicCache):
    """Stores post-RoPE K/V quantized to `bits`. Mirrors mlx-lm: the first prefill chunk attends to its own full-precision K/V and is stored
    quantized (the cache is converted after the first chunk); later chunks and decode steps attend to quantized K/V including their own."""

    def __init__(self, bits: int):
        super().__init__()
        self.bits = bits

    def update(self, key_states, value_states, layer_idx, *args, **kwargs):
        if self.bits >= 16:
            return super().update(key_states, value_states, layer_idx, *args, **kwargs)
        first = self.get_seq_length(layer_idx) == 0
        out = super().update(fake_quant(key_states, self.bits, GROUP), fake_quant(value_states, self.bits, GROUP), layer_idx, *args, **kwargs)
        return (key_states, value_states) if first else out


@torch.no_grad()
def prefill(model, cache, ids: list[int]) -> None:
    for s in range(0, len(ids), STEP):
        chunk = torch.tensor([ids[s:s + STEP]], device="cuda")
        model(input_ids=chunk, past_key_values=cache, use_cache=True, logits_to_keep=1)


@torch.no_grad()
def step_logits(model, cache, tok_id: int) -> torch.Tensor:
    return model(input_ids=torch.tensor([[tok_id]], device="cuda"), past_key_values=cache, use_cache=True).logits[0, -1].float()


def window_nll(model, ids: list[int], ctx: int, score: int, bits: int) -> float:
    """One scored token at a time, exactly like experiments/exp04_quality.py."""
    cache = QuantCache(bits)
    prefill(model, cache, ids[: ctx - 1])
    nll = torch.zeros((), device="cuda")
    for i in range(score):
        lp = torch.log_softmax(step_logits(model, cache, ids[ctx - 1 + i]), -1)
        nll -= lp[ids[ctx + i]]
    return nll.item() / score


@torch.no_grad()
def window_nll_batched(model, ids: list[int], ctx: int, score: int, bits: int) -> float:
    """Same quantity in ONE forward over the scored tokens. Equivalent to the stepwise loop: causal masking, and the scored tokens attend to
    quantized K/V (their own included) in both. NOT used for the reported results: it differs from the stepwise loop by about +-0.01 NLL at 16/8 bit and up to 0.2 at 4 bit (NLL 4-8) from bf16 numerics (analysis/check_batched_nll.py)."""
    cache = QuantCache(bits)
    prefill(model, cache, ids[: ctx - 1])
    chunk = torch.tensor([ids[ctx - 1: ctx - 1 + score]], device="cuda")
    logits = model(input_ids=chunk, past_key_values=cache, use_cache=True, logits_to_keep=score).logits[0].float()
    lp = torch.log_softmax(logits, -1)
    tgt = torch.tensor(ids[ctx: ctx + score], device="cuda")
    return -lp.gather(1, tgt[:, None]).mean().item()


def append(path: str, rows: list[dict]) -> None:
    path = path.replace(".csv", f"_{rows[0]['model']}.csv")
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        if new:
            w.writeheader()
        w.writerows(rows)


def fmt(q, choices, ans=None) -> str:
    s = q.strip() + "\n" + "\n".join(f"{l}. {c}" for l, c in zip("ABCD", choices)) + "\nAnswer:"
    return s + (f" {'ABCD'[ans]}\n\n" if ans is not None else "")


def build_prompt(row, dev: pd.DataFrame) -> str:
    shots = dev[dev.subject == row.subject]
    head = f"The following are multiple choice questions (with answers) about {row.subject.replace('_', ' ')}.\n\n"
    return head + "".join(fmt(r.question, r.choices, r.answer) for r in shots.itertuples()) + fmt(row.question, row.choices)


def run_nll(name, model, tok, text) -> None:
    ids = tok.encode(text[:6_000_000])
    score, windows, rows = 64, 20, []
    for ctx in (2048, 8192):
        stride = (len(ids) - ctx - score - 1) // windows
        for w in range(windows):
            win = ids[w * stride: w * stride + ctx + score]
            base = None
            for bits in BITS:
                nll = window_nll(model, win, ctx, score, bits)
                base = nll if bits == 16 else base
                rows.append(dict(model=name, ctx=ctx, window=w, bits=bits, nll=nll, d_nll=nll - base))
            print(f"{name} nll ctx={ctx} w={w} " + " ".join(f"{r['bits']}b={r['nll']:.3f}" for r in rows[-3:]), flush=True)
    append(os.path.join(OUT, "kvq_nll.csv"), rows)


def run_mmlu(name, model, tok) -> None:
    test = pd.read_parquet(os.path.join(MMLU, "test.parquet"))
    dev = pd.read_parquet(os.path.join(MMLU, "dev.parquet"))
    sample = test.sample(300, random_state=0).reset_index(drop=True)
    letter_ids = [tok.encode(f" {l}", add_special_tokens=False)[-1] for l in "ABCD"]
    assert len(set(letter_ids)) == 4
    rows = []
    for i, r in enumerate(sample.itertuples()):
        ids = tok.encode(build_prompt(r, dev))
        for bits in BITS:
            cache = QuantCache(bits)
            prefill(model, cache, ids[:-1])
            logits = step_logits(model, cache, ids[-1])
            rows.append(dict(model=name, bits=bits, q=i, pred=int(torch.argmax(logits[letter_ids]).item()), gold=int(r.answer)))
        if i % 50 == 0:
            print(f"{name} mmlu q={i}", flush=True)
    for x in rows:
        x["correct"] = int(x["pred"] == x["gold"])
    append(os.path.join(OUT, "kvq_mmlu.csv"), rows)


def run_passkey(name, model, tok, text, n=40, ctx=8192) -> None:
    rng = np.random.default_rng(7)
    filler = tok.encode(text[1_000_000:1_400_000], add_special_tokens=False)
    pre = tok.encode("There is an important pass key hidden in the text below. Memorize it.\n\n", add_special_tokens=False)
    q = tok.encode("\n\nWhat is the pass key? The pass key is", add_special_tokens=False)
    rows = []
    for t in range(n):
        key = str(int(rng.integers(10000, 100000)))
        needle = tok.encode(f"\nThe pass key is {key}. Remember it. {key} is the pass key.\n", add_special_tokens=False)
        room = ctx - len(pre) - len(needle) - len(q)
        depth = float(rng.uniform(0.1, 0.9))
        off = int(rng.integers(0, len(filler) - room))
        fill = filler[off: off + room]
        cut = int(depth * room)
        ids = pre + fill[:cut] + needle + fill[cut:] + q
        for bits in BITS:
            cache = QuantCache(bits)
            prefill(model, cache, ids[:-1])
            lg = step_logits(model, cache, ids[-1]); out = []
            for _ in range(8):
                nxt = int(torch.argmax(lg).item()); out.append(nxt); lg = step_logits(model, cache, nxt)
            ans = tok.decode(out)
            rows.append(dict(model=name, bits=bits, trial=t, depth=depth, key=key, answer=ans.strip(), correct=int(key in ans.replace(" ", ""))))
        print(f"{name} passkey t={t} " + " ".join(f"{r['bits']}b={r['correct']}" for r in rows[-3:]), flush=True)
    append(os.path.join(OUT, "kvq_passkey.csv"), rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default=",".join(MODELS))
    ap.add_argument("--tasks", default="nll,mmlu,passkey")
    a = ap.parse_args()
    os.makedirs(OUT, exist_ok=True)
    text = open(CORPUS).read()
    for name in a.models.split(","):
        path = os.path.join(HF, name)
        tok = AutoTokenizer.from_pretrained(path)
        model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.bfloat16).cuda().eval()
        t0 = time.time()
        for task in a.tasks.split(","):
            {"nll": lambda: run_nll(name, model, tok, text), "mmlu": lambda: run_mmlu(name, model, tok),
             "passkey": lambda: run_passkey(name, model, tok, text)}[task]()
            print(f"== {name} {task} done at {time.time() - t0:.0f}s", flush=True)
        del model
        torch.cuda.empty_cache()
    print("ALLDONE")


if __name__ == "__main__":
    main()
