"""Compare umsched.fakequant.fake_quant (PyTorch) with MLX's own quantize/dequantize on random and on skewed tensors (Amendment 21, check Q0)."""
import os, sys, tempfile
import numpy as np
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FQ_REF = os.environ.get("FQ_REF", os.path.join(tempfile.gettempdir(), "fq_ref.npz"))   # step 1 (--mlx-ref, needs MLX) writes it; step 2 (needs torch) reads it
if "--mlx-ref" in sys.argv:                                  # run with the MLX venv: write reference outputs
    import mlx.core as mx
    rng = np.random.default_rng(0)
    cases = {"normal": rng.normal(size=(4, 8, 300, 128)).astype(np.float32),
             "outlier": (rng.normal(size=(4, 8, 300, 128)) * (1 + 30 * (rng.random((1, 1, 1, 128)) < 0.05))).astype(np.float32),
             "head64": rng.normal(size=(2, 8, 100, 64)).astype(np.float32)}
    out = {}
    for k, x in cases.items():
        for b in (8, 4):
            wq, sc, bi = mx.quantize(mx.array(x), group_size=64, bits=b, stream=mx.cpu)
            out[f"{k}_{b}"] = np.array(mx.dequantize(wq, sc, bi, group_size=64, bits=b, stream=mx.cpu))
        out[k] = x
    np.savez(FQ_REF, **out); print("reference written")
else:
    import torch
    sys.path.insert(0, ROOT)
    from umsched.fakequant import fake_quant
    ref = np.load(FQ_REF)
    worst = 0.0
    for k in ("normal", "outlier", "head64"):
        x = torch.tensor(ref[k])
        for b in (8, 4):
            mine = fake_quant(x, b).numpy(); theirs = ref[f"{k}_{b}"]
            err = np.abs(mine - theirs); step = (x.reshape(*x.shape[:-1], -1, 64).amax(-1) - x.reshape(*x.shape[:-1], -1, 64).amin(-1)).numpy().max() / (2 ** b - 1)
            frac = float((err > 1e-5).mean()); worst = max(worst, float(err.max()) / step)
            print(f"{k:8s} {b}-bit: max |diff| {err.max():.2e} ({err.max()/step:.3f} of a quantization step), elements differing > 1e-5: {100*frac:.4f}%")
    print("PASS (every difference below 1 quantization step)" if worst < 1.0 else "FAIL")
