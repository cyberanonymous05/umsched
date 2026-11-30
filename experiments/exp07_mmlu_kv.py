"""Exp 07 -- task accuracy (MMLU, 5-shot, letter-logit scoring) under KV-cache precision: 16 vs 8 vs 4 bit.

Mirrors deployment: the prompt (all but the last token) is prefilled with the cache quantized after every chunk, then the last
token is fed as a decode step so the answer logits attend over the QUANTIZED cache. Paired exact McNemar test per model.
"""
from __future__ import annotations

import argparse
import csv
import importlib
import json
import os

import mlx.core as mx
import numpy as np
import pandas as pd
from mlx_lm import load
from mlx_lm.models.cache import make_prompt_cache
from scipy import stats

from umsched.models import STACK

gen = importlib.import_module("mlx_lm.generate")
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
N_Q, SEED, BITS = 300, 0, (16, 8, 4)


def fmt(q, choices, ans=None) -> str:
    s = q.strip() + "\n" + "\n".join(f"{l}. {c}" for l, c in zip("ABCD", choices)) + "\nAnswer:"
    return s + (f" {'ABCD'[ans]}\n\n" if ans is not None else "")


def build_prompt(row, dev: pd.DataFrame) -> str:
    shots = dev[dev.subject == row.subject]
    head = f"The following are multiple choice questions (with answers) about {row.subject.replace('_', ' ')}.\n\n"
    return head + "".join(fmt(r.question, r.choices, r.answer) for r in shots.itertuples()) + fmt(row.question, row.choices)


def predict(model, tok, letter_ids, text: str, bits: int, step: int = 2048) -> int:
    ids = tok.encode(text)
    cache = make_prompt_cache(model)
    kb = None if bits == 16 else bits
    pre = mx.array(ids[:-1])[None]
    for s in range(0, pre.shape[1], step):
        model(pre[:, s:s + step], cache=cache)
        gen.maybe_quantize_kv_cache(cache, 0, 64, kb)
        mx.eval([c.state for c in cache])
    logits = model(mx.array([[ids[-1]]]), cache=cache)[0, -1]
    return int(np.argmax([logits[i].item() for i in letter_ids]))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bits", default="16,8,4")
    ap.add_argument("--step", type=int, default=2048)
    ap.add_argument("--tag", default="")
    ap.add_argument("--n", type=int, default=N_Q, help="number of questions")
    ap.add_argument("--seed", type=int, default=SEED)
    ap.add_argument("--exclude-seed0", action="store_true", help="drop the 300 questions of the original seed-0 sample first (independent data; Amendment 32)")
    a = ap.parse_args()
    bits_list = tuple(int(b) for b in a.bits.split(","))
    test = pd.read_parquet(os.path.join(ROOT, "results", "data", "mmlu", "test.parquet"))
    dev = pd.read_parquet(os.path.join(ROOT, "results", "data", "mmlu", "dev.parquet"))
    if a.exclude_seed0:
        used = test.sample(N_Q, random_state=SEED).index
        test = test.drop(index=used)
    sample = test.sample(a.n, random_state=a.seed).reset_index(drop=True)
    rows, summary = [], []
    for key, spec in STACK.items():
        model, tok = load(spec.resolve())
        letter_ids = [tok.encode(f" {l}", add_special_tokens=False)[-1] for l in "ABCD"]
        assert len(set(letter_ids)) == 4
        prompts = [build_prompt(r, dev) for r in sample.itertuples()]
        preds = {b: [predict(model, tok, letter_ids, p, b, a.step) for p in prompts] for b in bits_list}
        gold = sample.answer.to_numpy()
        for b in bits_list:
            for i, p in enumerate(preds[b]):
                rows.append(dict(model=key, bits=b, q=i, pred=p, gold=int(gold[i]), correct=int(p == gold[i])))
        acc = {b: float(np.mean(np.array(preds[b]) == gold)) for b in bits_list}
        for b in [x for x in bits_list if x != 16]:
            a16 = np.array(preds[16]) == gold; ab = np.array(preds[b]) == gold
            n01, n10 = int((a16 & ~ab).sum()), int((~a16 & ab).sum())          # discordant pairs
            p = float(stats.binomtest(min(n01, n10), n01 + n10, 0.5).pvalue) if n01 + n10 else 1.0
            summary.append(dict(model=key, bits=b, step=a.step, acc16=acc[16], acc=acc[b], diff=acc[b] - acc[16], n=a.n,
                                lost=n01, gained=n10, mcnemar_p=p))
            print(f"{key:10s} acc16={acc[16]:.3f} acc{b}={acc[b]:.3f} diff={acc[b] - acc[16]:+.3f} discordant={n01}/{n10} p={p:.3f}", flush=True)
        del model
        mx.clear_cache()
    pd.DataFrame(rows).to_csv(os.path.join(ROOT, "results", f"exp07_mmlu_rows{a.tag}.csv"), index=False)
    out = os.path.join(ROOT, "results", f"exp07_mmlu_summary{a.tag}.csv")
    pd.DataFrame(summary).to_csv(out, index=False)
    print("OUT", out)


if __name__ == "__main__":
    main()
