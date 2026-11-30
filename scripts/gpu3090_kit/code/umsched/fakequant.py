"""PyTorch re-implementation of MLX's affine group quantizer (quantize -> dequantize), used to emulate mlx-lm's quantized KV cache in an
independent implementation (PREREGISTRATION Amendment 21). Groups of `group` consecutive elements along the last axis, `bits` per element.
Checked against mx.quantize / mx.dequantize by analysis/check_fakequant.py."""
from __future__ import annotations

import torch


def fake_quant(x: torch.Tensor, bits: int, group: int = 64) -> torch.Tensor:
    shape, dt = x.shape, x.dtype
    w = x.float().reshape(*shape[:-1], shape[-1] // group, group)
    n_bins = float(2 ** bits - 1)
    w_max, w_min = w.amax(-1, keepdim=True), w.amin(-1, keepdim=True)
    scale = ((w_max - w_min) / n_bins).clamp_min(1e-7)
    side = w_min.abs() > w_max.abs()                       # which end of the range is exactly representable
    scale = torch.where(side, scale, -scale)
    edge = torch.where(side, w_min, w_max)
    q0 = torch.round(edge / scale)
    at_zero = q0 == 0
    scale = torch.where(at_zero, scale, edge / q0)
    bias = torch.where(at_zero, torch.zeros_like(edge), edge)
    q = torch.round((w - bias) / scale).clamp(0, n_bins)
    return (q * scale + bias).reshape(shape).to(dt)
