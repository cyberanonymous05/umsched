"""POST HOC (Amendment 39): how far does the peak-memory predictor generalize inside this machine? CPU only, existing requests.
(1) context extrapolation: per-model linear fit on requests with <= 4,000 tokens, tested on longer ones;
(2) leave-one-model-out: one pooled linear model with architecture features (weights, KV bytes per token x tokens) fitted on three models and applied to the fourth;
(A third check, against the isolated exp08 runs, was dropped: even the 16-bit default-chunk case differs by 0.9 GiB, so the two experiments' peak definitions are not comparable.)
Compared with the analytic baseline of the controller. Writes results/predictor_generalization.json."""
import json, os, sys
import numpy as np, pandas as pd
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT); sys.path.insert(0, os.path.join(ROOT, "analysis"))
from footprint_predictor import requests, analytic, TRAIN, TEST  # noqa: E402
from umsched.models import STACK  # noqa: E402
from umsched.policies import WEIGHTS_GIB  # noqa: E402
GIB = 2 ** 30
tr, te = requests(TRAIN), requests(TEST); allr = pd.concat([tr, te], ignore_index=True)
allr = allr[allr.bits == 16].copy(); allr["kvb"] = [STACK[m].kv_bytes_per_token(16) for m in allr.model]
allr["analytic"] = analytic(allr.assign(bits=16))
mae = lambda e: float(np.median(np.abs(e)))
out = {"requests_16bit": int(len(allr))}
# (1) context extrapolation
short, long_ = allr[allr.tokens <= 4000], allr[allr.tokens > 4000]
err_l, err_a = [], []
for m, g in short.groupby("model"):
    X = np.c_[np.ones(len(g)), g.tokens / 1000]; coef = np.linalg.lstsq(X, g.peak - WEIGHTS_GIB[m], rcond=None)[0]
    t = long_[long_.model == m]
    if len(t):
        pred = WEIGHTS_GIB[m] + coef[0] + coef[1] * t.tokens / 1000; err_l += list(pred - t.peak); err_a += list(t.analytic - t.peak)
out["context_extrapolation"] = dict(train_max_tokens=4000, n_test=len(err_l), learned_median_abs_gib=mae(err_l), analytic_median_abs_gib=mae(err_a), learned_p95_abs_gib=float(np.percentile(np.abs(err_l), 95)), analytic_p95_abs_gib=float(np.percentile(np.abs(err_a), 95)))
# (2) leave-one-model-out
res = {}
for hold in allr.model.unique():
    a, b = allr[allr.model != hold], allr[allr.model == hold]
    f = lambda d: np.c_[np.ones(len(d)), [WEIGHTS_GIB[m] for m in d.model], d.tokens * d.kvb / GIB]
    coef = np.linalg.lstsq(f(a), a.peak, rcond=None)[0]
    res[hold] = dict(learned_median_abs_gib=mae(f(b) @ coef - b.peak), analytic_median_abs_gib=mae(b.analytic - b.peak), n=int(len(b)))
out["leave_one_model_out"] = res
json.dump(out, open(os.path.join(ROOT, "results", "predictor_generalization.json"), "w"), indent=1)
print(json.dumps(out, indent=1))
