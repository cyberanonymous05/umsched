"""Per-channel key KV cache for MLX (reviewer round, Nov 2026; PREREGISTRATION Amendment 33).

KIVI-style: keys are quantized per CHANNEL over blocks of 64 tokens (the block is transposed so mx.quantize's per-row groups run over tokens), the newest
(< 64) key tokens stay in bf16 until a block fills; values are quantized per token with group size 64. Quantized data are what is stored; keys and values are
dequantized when fetched for attention, so attention itself is the ordinary fused kernel (the transient is one layer's full-precision K and V). As in mlx-lm's own
quantized cache and in the PyTorch experiment, the first chunk of a prompt attends to its own full-precision keys and values.
"""
from __future__ import annotations

import mlx.core as mx
from mlx_lm.models.cache import _BaseCache

BLOCK = 64


class ChannelQuantKVCache(_BaseCache):
    def __init__(self, kbits: int = 4, vbits: int = 4, group: int = 64, block: int = BLOCK):
        self.kbits, self.vbits, self.group, self.block = kbits, vbits, group, block
        self.kq = self.vq = self.kres = None
        self.offset = 0

    def update_and_fetch(self, keys, values):
        first = self.offset == 0
        kk = keys if self.kres is None else mx.concatenate([self.kres, keys], axis=2)
        nb = kk.shape[2] // self.block
        if nb:
            B, H, _, d = kk.shape
            blk = kk[:, :, : nb * self.block, :].reshape(B, H, nb, self.block, d).transpose(0, 1, 2, 4, 3)          # [B,H,nb,d,64]: one row per channel
            q = mx.quantize(blk, group_size=self.block, bits=self.kbits)
            self.kq = q if self.kq is None else tuple(mx.concatenate([a, b], axis=2) for a, b in zip(self.kq, q))
        self.kres = kk[:, :, nb * self.block:, :]
        vq = mx.quantize(values, group_size=self.group, bits=self.vbits)
        self.vq = vq if self.vq is None else tuple(mx.concatenate([a, b], axis=2) for a, b in zip(self.vq, vq))
        self.offset += keys.shape[2]
        if first:
            return keys, values
        parts = []
        if self.kq is not None:
            dq = mx.dequantize(*self.kq, group_size=self.block, bits=self.kbits)                                 # [B,H,nb,d,64]
            B, H, nbb, d, _ = dq.shape
            parts.append(dq.transpose(0, 1, 2, 4, 3).reshape(B, H, nbb * self.block, d))
        if self.kres.shape[2]:
            parts.append(self.kres)
        kfull = parts[0] if len(parts) == 1 else mx.concatenate(parts, axis=2)
        vfull = mx.dequantize(*self.vq, group_size=self.group, bits=self.vbits)
        return kfull, vfull

    @property
    def state(self):
        return [a for a in (*(self.kq or ()), self.kres, *(self.vq or ())) if a is not None]

    @state.setter
    def state(self, v):
        raise NotImplementedError

    @property
    def nbytes(self):
        return sum(a.nbytes for a in self.state)

    def size(self):
        return self.offset

    def empty(self):
        return self.offset == 0
