"""The wired-memory gate must never predict less for a longer context, nor less than the analytic KV footprint (Amendment 45 follow-up). Run: python tests/test_safety_gate.py"""
import json, os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, ROOT)
from umsched import safety  # noqa: E402
from umsched.models import STACK  # noqa: E402
A = ["router", "extractor", "summarizer", "reasoner"]; CTX = (512, 1024, 2048, 4096, 6144, 8192, 12288, 16384)


def _configs_available():
    """The gate reads each model's config.json (models/ or the Hugging Face cache); without the models this test cannot run."""
    for t in A:
        if os.path.exists(os.path.join(STACK[t].resolve(), "config.json")):
            continue
        try:
            from huggingface_hub import try_to_load_from_cache
            if isinstance(try_to_load_from_cache(STACK[t].repo, "config.json"), str):
                continue
        except Exception:
            pass
        return False
    return True


if not _configs_available():
    import pytest
    pytest.skip("model config.json files not available: fetch the models first (README, Reproduce)", allow_module_level=True)
cal = json.load(open(os.path.join(ROOT, "results", "calibration.json")))["models"]; base = sum(cal[m]["weights_gb"] for m in A) + safety.MARGIN_GIB; bad = []
for t in A:
    for bits in (16, 8):
        prev = 0.0
        for c in CTX:
            p = safety.predict_wired_gib(A, t, c, 64, 0.0, bits, now_wired_gib=0.0) - base
            floor = (c + 64) * STACK[t].kv_bytes_per_token(16) / safety.GIB + cal[t]["workspace_gb"]
            if bits == 16 and p < floor - 1e-6: bad.append(f"{t} {c}: {p:.2f} below analytic {floor:.2f}")
            if bits == 16 and p < prev - 1e-6: bad.append(f"{t} {c}: {p:.2f} below shorter context {prev:.2f}")
            prev = max(prev, p)
print("FAIL" if bad else "PASS", len(bad)); [print("  ", b) for b in bad[:6]]; sys.exit(bool(bad))
