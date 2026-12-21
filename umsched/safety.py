"""Pre-flight safety gate for memory-stress cells, based on the invariant that actually governs failure here.

Three kernel panics on this machine (results/known_failures.json) all occurred at 14.88-14.89 GiB WIRED of 16 GiB
(93% of RAM), across a one-model and a four-model stack, 16K and 32K contexts, and both KV precisions, always as
`watchdog timeout: no checkins from watchdogd`. Demand/capacity (rho) does NOT predict them: the third panic had a
predicted rho of 0.84 because analytic demand ignores the wired ballast. Wired memory does predict them.

Any cell that wires memory must pass `check_cell` BEFORE it starts. The ceiling is deliberately well below the
observed panic level, and below the highest levels observed without a panic (14.85 GiB in a cell the monitor aborted 9 s later; 14.81 GiB in a
completed cell). Retrospective validation on every single-target cell: analysis/gate_validation.py.
"""
from __future__ import annotations

from dataclasses import dataclass

from . import sysmon
from .models import STACK

GIB = float(1 << 30)
WIRED_CEILING_GIB = 13.0        # observed panics at 14.88-14.89; highest survived 14.85 (aborted) / 14.81 (completed)
PANIC_OBSERVED_GIB = 14.88
MARGIN_GIB = 1.0                # for growth the fitted models do not capture
FIT_CTX_MAX = 16384             # the peak model was fitted up to this context; beyond it we refuse rather than extrapolate
BETA_BYTES_PER_SCORE = 4.12     # fitted transient of the non-fused quantized attention path (results/kv8_mechanism.csv)


@dataclass
class Verdict:
    ok: bool
    predicted_wired_gib: float
    detail: str


_Q_HEADS = {"router": 16, "extractor": 32, "summarizer": 16, "reasoner": 32}   # num_attention_heads of the pinned configs (results/kv8_mechanism.csv)


def _cfg_heads(target: str) -> int:
    import json
    import os
    if target in _Q_HEADS:
        return _Q_HEADS[target]
    local = os.path.join(STACK[target].resolve(), "config.json")
    if not os.path.exists(local):
        from huggingface_hub import try_to_load_from_cache
        local = try_to_load_from_cache(STACK[target].repo, "config.json")
    return int(json.load(open(local))["num_attention_heads"])


def predict_wired_gib(models: list[str], target: str, ctx: int, gen: int, ballast_gib: float,
                      kv_bits: int = 16, prefill_step: int = 2048, cal: dict | None = None,
                      now_wired_gib: float | None = None, margin_gib: float | None = None) -> float:
    """Current wired memory plus everything this cell will wire.

    The target's peak above its weights comes from the MEASURED peak model (results/footprint_model.json, F22) rather
    than analytic KV arithmetic, because the analytic form underestimated the long-context workspace badly enough to
    let a cell through that then panicked the machine. When the KV cache is quantized we add the transient of the
    non-fused attention path, beta * heads * chunk * context (F35), which analytic KV also omits. MLX keeps its GPU
    buffers wired, so all of this counts against the ceiling.
    """
    import json
    import os
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    if cal is None:
        cal = json.load(open(os.path.join(root, "results", "calibration.json")))["models"]
    now_wired = sysmon.vm_stat().get("wired", 0) / GIB if now_wired_gib is None else now_wired_gib   # explicit value: retrospective use
    weights = sum(cal[m]["weights_gb"] for m in models)
    tokens = ctx + gen
    peak_above = None
    try:
        fm = json.load(open(os.path.join(root, "results", "footprint_model.json")))
        par = fm.get(f"{target}|16")
        if par:
            x = tokens / 1000.0
            peak_above = sum(c * x ** k for k, c in enumerate(par["coef"]))
    except OSError:
        pass
    # The polynomial is trained beyond about 5K tokens only for the reasoner; for the other models it turns negative at longer contexts
    # (router at 8K: -3.0 GiB against 1.5 measured). Never predict less than the analytic footprint, nor less than at a shorter context.
    if peak_above is not None:
        c = par["coef"]; v = -c[1] / (2 * c[2]) if len(c) == 3 and c[2] < 0 else x          # vertex of a concave quadratic
        peak_above = max(peak_above, sum(q * min(x, max(0.0, v)) ** k for k, q in enumerate(c)))
    analytic = tokens * STACK[target].kv_bytes_per_token(16) / GIB + cal[target]["workspace_gb"]
    peak_above = analytic if peak_above is None else max(peak_above, analytic)
    if kv_bits and kv_bits < 16:
        scores = BETA_BYTES_PER_SCORE * _cfg_heads(target) * min(prefill_step, ctx) * ctx / GIB
        kv_saving = tokens * (STACK[target].kv_bytes_per_token(16) - STACK[target].kv_bytes_per_token(kv_bits)) / GIB
        peak_above += max(0.0, scores - kv_saving)
    return now_wired + ballast_gib + weights + max(0.0, peak_above) + (MARGIN_GIB if margin_gib is None else margin_gib)


def check_cell(models: list[str], target: str, ctx: int, gen: int, ballast_gib: float, kv_bits: int = 16,
               prefill_step: int = 2048, ceiling_gib: float = WIRED_CEILING_GIB) -> Verdict:
    if ctx > FIT_CTX_MAX:
        return Verdict(False, float("nan"), f"context {ctx} exceeds the fitted range ({FIT_CTX_MAX}); "
                                            f"refusing rather than extrapolating the peak model")
    w = predict_wired_gib(models, target, ctx, gen, ballast_gib, kv_bits, prefill_step)
    ok = w <= ceiling_gib
    return Verdict(ok, w, f"predicted wired {w:.2f} GiB vs ceiling {ceiling_gib:.2f} "
                          f"(panics observed at {PANIC_OBSERVED_GIB:.2f})")
