"""Synthetic request traces: per-model Poisson (optionally ON/OFF bursty), lognormal lengths."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .worker import Request


@dataclass(frozen=True)
class StreamSpec:
    model: str
    rate_rps: float            # mean arrival rate while ON
    prompt_median: int
    prompt_sigma: float = 0.6  # lognormal sigma
    gen_median: int = 64
    gen_sigma: float = 0.4
    prompt_max: int = 16384
    gen_max: int = 512


def make_trace(streams: list[StreamSpec], duration_s: float, seed: int,
               burst_on_s: float | None = None, burst_off_s: float = 0.0) -> list[Request]:
    """Deterministic given `seed`. Bursty: arrivals only during ON windows of length burst_on_s,
    separated by burst_off_s of silence; rate during ON is scaled so the long-run mean is preserved."""
    rng = np.random.default_rng(seed)
    reqs: list[Request] = []
    rid = 0
    for sp in streams:
        duty = 1.0 if not burst_on_s else burst_on_s / (burst_on_s + burst_off_s)
        lam = sp.rate_rps / duty
        t = 0.0
        while True:
            t += rng.exponential(1.0 / lam)
            if t >= duration_s:
                break
            if burst_on_s:
                phase = t % (burst_on_s + burst_off_s)
                if phase > burst_on_s:
                    continue
            n_p = int(np.clip(rng.lognormal(np.log(sp.prompt_median), sp.prompt_sigma), 16, sp.prompt_max))
            n_g = int(np.clip(rng.lognormal(np.log(sp.gen_median), sp.gen_sigma), 4, sp.gen_max))
            reqs.append(Request(rid=rid, model=sp.model, n_prompt=n_p, n_gen=n_g,
                                corpus_off=int(rng.integers(0, 250_000)), t_arrival=float(t)))
            rid += 1
    reqs.sort(key=lambda r: r.t_arrival)
    for i, r in enumerate(reqs):
        r.rid = i
    return reqs


# default four-model agentic mix (rates are placeholders; Exp02 sweeps a load multiplier)
DEFAULT_STREAMS = [
    StreamSpec("router",     0.50, prompt_median=256,  gen_median=16),
    StreamSpec("extractor",  0.25, prompt_median=1500, gen_median=96),
    StreamSpec("summarizer", 0.15, prompt_median=3000, gen_median=160),
    StreamSpec("reasoner",   0.08, prompt_median=2500, gen_median=256, prompt_max=12288),
]


# ---------------------------------------------------------------------------------------------
# Trace-driven workload derived from the public Azure LLM inference traces (2023).
# What is real: arrival burstiness and prompt/generation length distributions.
# What is synthetic (and must be disclosed in the paper): time is dilated to on-device rates and
# requests are assigned to the four SLM roles at random with fixed probabilities.
# ---------------------------------------------------------------------------------------------
import os as _os

import pandas as _pd

AZURE_DIR = _os.path.join(_os.path.dirname(_os.path.dirname(_os.path.abspath(__file__))), "results", "data", "azure")
ROLE_PROBS = {"router": 0.50, "extractor": 0.20, "summarizer": 0.20, "reasoner": 0.10}
GEN_CAPS = {"router": 32, "extractor": 192, "summarizer": 256, "reasoner": 384}
PROMPT_CAPS = {"router": 1024, "extractor": 8192, "summarizer": 12288, "reasoner": 12288}


def load_azure(kind: str = "conv") -> _pd.DataFrame:
    d = _pd.read_csv(_os.path.join(AZURE_DIR, f"AzureLLMInferenceTrace_{kind}.csv"))
    t = _pd.to_datetime(d["TIMESTAMP"])
    return _pd.DataFrame({"t": (t - t.iloc[0]).dt.total_seconds(), "ctx": d["ContextTokens"], "gen": d["GeneratedTokens"]})


def make_trace_azure(kind: str, rate_rps: float, duration_s: float, seed: int,
                     models: list[str] | None = None) -> list[Request]:
    """Take a random contiguous window of the real trace, dilate time so the mean rate is
    `rate_rps`, keep real inter-arrival structure and lengths, assign roles at random."""
    rng = np.random.default_rng(seed)
    df = load_azure(kind)
    span = float(df.t.iloc[-1] - df.t.iloc[0])
    dil = (len(df) / span) / rate_rps                       # real rate / target rate
    win = duration_s / dil                                  # real seconds covered by the window
    t0 = float(rng.uniform(0, max(1e-6, span - win)))
    w = df[(df.t >= t0) & (df.t < t0 + win)]
    roles = [m for m in ROLE_PROBS if models is None or m in models]
    p = np.array([ROLE_PROBS[m] for m in roles]); p = p / p.sum()
    reqs: list[Request] = []
    for rid, (t, c, g) in enumerate(zip(w.t.to_numpy(), w.ctx.to_numpy(), w.gen.to_numpy())):
        m = str(rng.choice(roles, p=p))
        reqs.append(Request(rid=rid, model=m, n_prompt=int(np.clip(c, 16, PROMPT_CAPS[m])),
                            n_gen=int(np.clip(g, 4, GEN_CAPS[m])), corpus_off=int(rng.integers(0, 250_000)),
                            t_arrival=float((t - t0) * dil)))
    return reqs
