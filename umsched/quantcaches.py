"""Fake-quantized KV caches for quality tests (Amendment 46): Hadamard-rotated uniform 4-bit, and a KVQuant-style cache.
Every cache here stores dequantized values, so it measures quality only and saves no memory. The first prefill chunk attends to raw keys and values, as in exp17 and exp21.

KVQuant-style (after Hooper et al., 2024): keys per channel BEFORE RoPE, values per token, a non-uniform 16-level codebook per layer fitted offline by Fisher-weighted 1-D k-means,
1% outliers (0.5% per tail) kept exactly, first token kept exactly. Our simplifications: codebooks per layer rather than per head group, calibration on 16 x 512 tokens, no integer packing, no sparse kernel."""
from __future__ import annotations

import mlx.core as mx
import numpy as np
from mlx_lm.models.cache import KVCache


def inv_rope(r, x, off: int):
    if hasattr(r, "_freqs"):
        return mx.fast.rope(x, r.dims, traditional=r.traditional, base=None, scale=-1.0, offset=off, freqs=r._freqs)
    return mx.fast.rope(x, r.dims, traditional=r.traditional, base=r.base, scale=-r.scale, offset=off)


def uniform_fq(x, bits: int = 4, group: int = 64):
    return mx.dequantize(*mx.quantize(x, group_size=group, bits=bits), group_size=group, bits=bits)


def hadamard(n: int, seed: int = 0):
    h = np.ones((1, 1))
    while h.shape[0] < n:
        h = np.block([[h, h], [h, -h]])
    sign = np.random.default_rng(seed).choice([-1.0, 1.0], size=n)
    return mx.array((sign[:, None] * h / np.sqrt(n)).astype(np.float32))           # orthogonal: D H / sqrt(n)


class FakeCache(KVCache):
    """Applies fq(keys, values, offset) to what is stored; the first chunk returns raw values."""

    def __init__(self, fq):
        super().__init__(); self.fq = fq

    def update_and_fetch(self, keys, values):
        first = self.offset == 0
        kq, vq = self.fq(keys, values, self.offset)
        out = super().update_and_fetch(kq.astype(keys.dtype), vq.astype(values.dtype))
        return (keys, values) if first else out


def rotated_fq(hd: int, bits: int = 4, group: int = 64):
    R = hadamard(hd)

    def fq(k, v, off):
        f = lambda x: uniform_fq(x.astype(mx.float32) @ R, bits, group) @ R.T
        return f(k), f(v)
    return fq


def nearest(xn, code):
    """Nearest entry of a sorted 1-D codebook."""
    b = (code[1:] + code[:-1]) / 2
    return code[(xn[..., None] > b).sum(axis=-1)]


def token_range(v, frac: float):
    """v [B,H,T,d] -> per-token lo/hi after dropping the frac smallest and largest entries over all heads and channels, shape [B,1,T,1]."""
    B, H, T, d = v.shape
    s = mx.sort(v.transpose(0, 2, 1, 3).reshape(B, T, H * d), axis=-1); k = int(np.ceil(frac * H * d))
    return s[..., k][:, None, :, None], s[..., H * d - 1 - k][:, None, :, None]


def kvquant_fq(rope, cal, codebook: bool = True, outliers: bool = True, levels: int = 16, frac: float = 0.005):
    klo, khi = cal["klo"], cal["khi"]; kmid, kscale = (khi + klo) / 2, mx.maximum((khi - klo) / 2, 1e-6)
    uni = mx.array(np.linspace(-1, 1, levels).astype(np.float32))
    kc, vc = (cal["kcode"], cal["vcode"]) if codebook else (uni, uni)

    def fq(k, v, off):
        kp = inv_rope(rope, k.astype(mx.float32), off); v = v.astype(mx.float32)
        q = nearest(mx.clip((kp - kmid) / kscale, -1, 1), kc) * kscale + kmid
        if outliers:
            q = mx.where((kp < klo) | (kp > khi), kp, q)
        lo, hi = token_range(v, frac); mid, sc = (hi + lo) / 2, mx.maximum((hi - lo) / 2, 1e-6)
        w = nearest(mx.clip((v - mid) / sc, -1, 1), vc) * sc + mid
        if outliers:
            w = mx.where((v < lo) | (v > hi), v, w)
        if off == 0:                                                                # first token exact
            q = mx.concatenate([kp[:, :, :1], q[:, :, 1:]], axis=2); w = mx.concatenate([v[:, :, :1], w[:, :, 1:]], axis=2)
        return rope(q, offset=off), w
    return fq


class _Tap(KVCache):
    """Adds a zero perturbation (for gradients) and records keys and values; stores nothing else."""

    def __init__(self, dk=None, dv=None):
        super().__init__(); self.dk, self.dv, self.rec = dk, dv, None

    def update_and_fetch(self, keys, values):
        self.rec = (keys, values); self.offset += keys.shape[2]
        return (keys, values) if self.dk is None else (keys + self.dk, values + self.dv)


def weighted_kmeans(x, w, levels: int = 16, iters: int = 60):
    o = np.argsort(x); x, w = x[o].astype(np.float64), w[o].astype(np.float64) + 1e-30
    c = np.quantile(x, (np.arange(levels) + 0.5) / levels)
    cw, cx = np.concatenate([[0], np.cumsum(w)]), np.concatenate([[0], np.cumsum(w * x)])
    for _ in range(iters):
        e = np.concatenate([[0], np.searchsorted(x, (c[1:] + c[:-1]) / 2), [len(x)]])
        W, X = cw[e[1:]] - cw[e[:-1]], cx[e[1:]] - cx[e[:-1]]
        n = np.sort(np.where(W > 0, X / np.maximum(W, 1e-300), c))
        if np.abs(n - c).max() < 1e-7:
            break
        c = n
    return mx.array(c.astype(np.float32))


def calibrate(model, seqs, frac: float = 0.005, levels: int = 16, cap: int = 200_000):
    """Per-layer KVQuant-style calibration. seqs: equal-length token lists, disjoint from the evaluation text."""
    L, T = len(model.layers), len(seqs[0]); ropes = [l.self_attn.rope for l in model.layers]
    Ks, Vs, GK, GV = [[[] for _ in range(L)] for _ in range(4)]
    for ids in seqs:
        x = mx.array(ids)[None]; taps = [_Tap() for _ in range(L)]; mx.eval(model(x, cache=taps)); rec = [t.rec for t in taps]
        z = [(mx.zeros(k.shape, dtype=mx.float32), mx.zeros(v.shape, dtype=mx.float32)) for k, v in rec]

        def loss(d):
            lg = model(x, cache=[_Tap(a.astype(k.dtype), b.astype(v.dtype)) for (a, b), (k, v) in zip(d, rec)])[0, :-1].astype(mx.float32)
            return (mx.logsumexp(lg, axis=-1) - mx.take_along_axis(lg, x[0, 1:, None], axis=-1)[:, 0]).sum()
        g = mx.grad(loss)(z); mx.eval(g)
        for i in range(L):
            un = lambda a: np.array(inv_rope(ropes[i], a.astype(mx.float32), 0)[0, :, 1:])          # drop token 0; gradient un-rotates like the key (orthogonal map)
            Ks[i].append(un(rec[i][0])); GK[i].append(un(g[i][0]) ** 2)
            Vs[i].append(np.array(rec[i][1].astype(mx.float32))[0, :, 1:]); GV[i].append(np.array(g[i][1])[0, :, 1:] ** 2)
        del g, z, rec, taps; mx.clear_cache()
    rng, out = np.random.default_rng(0), []
    for i in range(L):
        K, gk = np.concatenate(Ks[i], 1), np.concatenate(GK[i], 1); V, gv = np.concatenate(Vs[i], 1), np.concatenate(GV[i], 1)
        lo, hi = np.quantile(K, frac, axis=1, keepdims=True), np.quantile(K, 1 - frac, axis=1, keepdims=True)
        mid, sc = (hi + lo) / 2, np.maximum((hi - lo) / 2, 1e-6); m = (K >= lo) & (K <= hi)
        xn, wt = ((K - mid) / sc)[m], (gk * sc ** 2)[m]; s = rng.choice(len(xn), min(cap, len(xn)), replace=False); kc = weighted_kmeans(xn[s], wt[s], levels)
        H, TT, d = V.shape; f = np.sort(V.transpose(1, 0, 2).reshape(TT, H * d), axis=1); k = int(np.ceil(frac * H * d))
        vlo, vhi = f[:, k][None, :, None], f[:, H * d - 1 - k][None, :, None]; vm, vs = (vhi + vlo) / 2, np.maximum((vhi - vlo) / 2, 1e-6); m = (V >= vlo) & (V <= vhi)
        xn, wt = ((V - vm) / vs)[m], (gv * vs ** 2)[m]; s = rng.choice(len(xn), min(cap, len(xn)), replace=False); vc = weighted_kmeans(xn[s], wt[s], levels)
        out.append(dict(klo=mx.array(lo[None].astype(np.float32)), khi=mx.array(hi[None].astype(np.float32)), kcode=kc, vcode=vc))
    return out
