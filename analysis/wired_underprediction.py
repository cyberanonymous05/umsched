"""Signed errors of the peak-memory prediction against SYSTEM wired memory (reviewer request, third version). No new runs.

Sign convention: error = predicted - measured, so a NEGATIVE error is an under-prediction (unsafe direction).

The footprint of request j is the admission rule's estimate F_j = weights_j + max(fitted, analytic) peak above the weights
(+ the non-fused attention transient for quantized KV at the request's prefill chunk), i.e. umsched.safety.predict_wired_gib
for one model with no margin. MLX wires a model's weights and working memory only while it executes, so F_j includes the weights.

A. Isolated requests (one model per fresh process, 8K tokens; exp12, exp14): F_j and MLX's own peak counter against the
   measured increase of system wired memory, by model and KV precision / prefill chunk.
B. Single-target cells (four models resident, 2K-16K tokens, 0-7 GiB wired ballast; gate_validation.csv): the safety gate's
   prediction of the peak system wired total (idle wired + ballast + weights + target's peak) against the observed peak, by context.
C. Concurrent cells (every 4 Hz telemetry sample with at least one executing request): W_idle + sum_j F_j over executing
   requests against measured system wired memory, by number of executing requests. W_idle = wired memory at the most recent
   sample of the same cell with no executing request (it includes ballast, the OS and every other wired allocation). A request
   counts from its start to 0.5 s after its end (release lag). A start-up transient at each cell's first request is reported
   separately (see part_c). Samples with exactly one executing request are also broken down by that request's model, KV
   precision and prompt length.

Usage: python3 analysis/wired_underprediction.py RAW_DIR      Writes results/wired_underprediction.json
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from umsched.safety import predict_wired_gib  # noqa: E402

R = os.path.join(ROOT, "results")
G = float(1 << 30)
CAL = json.load(open(os.path.join(R, "calibration.json")))["models"]
NAME = {"router": "Qwen3-0.6B", "extractor": "Llama-3.2-1B", "summarizer": "Qwen3-1.7B", "reasoner": "Qwen3-4B"}


def F(model: str, n_prompt: int, n_gen: int, bits: int | None, step: int | None) -> float:
    """Admission footprint in GiB, weights included, no margin."""
    return predict_wired_gib([model], model, int(n_prompt), int(n_gen), 0.0, kv_bits=int(bits or 16),
                             prefill_step=int(step or 2048), cal=CAL, now_wired_gib=0.0, margin_gib=0.0)


def summ(e: np.ndarray) -> dict:
    e = np.asarray(e, float)
    return dict(n=int(len(e)), median=round(float(np.median(e)), 3), min=round(float(e.min()), 3),
                p01=round(float(np.percentile(e, 1)), 3), share_under=round(float((e < 0).mean()), 4),
                share_under_1gib=round(float((e < -1.0).mean()), 4))


def part_a() -> dict:
    out = {}
    frames = []
    for fn, cond_map in (("exp12_wired_accounting.csv", None), ("exp14_kvwired_accounting.csv", None)):
        p = os.path.join(R, fn)
        if os.path.exists(p):
            frames.append(pd.read_csv(p).assign(src=fn))
    d = pd.concat(frames, ignore_index=True)
    rows = []
    for r in d.itertuples():
        c = str(r.cond)
        bits = 8 if c.startswith("kv8") else 16          # exp14: fp16_2048, kv8_2048, kv8_256; exp12: MLX wired-limit settings, 16-bit
        step = 256 if c.endswith("_256") else 2048
        pred = F(r.model, 8192, int(r.n_tokens), bits, step)   # 8K-token prompt, n_tokens generated
        rows.append(dict(model=NAME.get(r.model, r.model), cond=c, src=r.src, bits=bits, step=step, measured=r.d_wired_gen_peak_gib,
                         rule=pred, mlx_counter=r.mlx_peak_gib, err_rule=pred - r.d_wired_gen_peak_gib,
                         err_counter=r.mlx_peak_gib - r.d_wired_gen_peak_gib))
    a = pd.DataFrame(rows)
    a.to_csv(os.path.join(R, "wired_underprediction_isolated.csv"), index=False)
    g = a.groupby(["model", "bits", "step"]).agg(n=("err_rule", "size"), measured=("measured", "median"), rule=("rule", "median"),
                                                 err_rule_min=("err_rule", "min"), err_rule_med=("err_rule", "median"),
                                                 err_counter_min=("err_counter", "min"), err_counter_med=("err_counter", "median")).round(3)
    out["by_model_precision"] = g.reset_index().to_dict("records")
    out["rule_all"] = summ(a.err_rule.to_numpy())
    out["counter_all"] = summ(a.err_counter.to_numpy())
    return out


def part_b() -> dict:
    g = pd.read_csv(os.path.join(R, "gate_validation.csv"))
    g = g[g.completed == True]  # noqa: E712
    out = {}
    for ctx, x in g.groupby("ctx"):
        out[int(ctx)] = dict(no_margin=summ(x.predicted_gib - x.observed_peak_gib), with_margin=summ(x.gate_value_gib - x.observed_peak_gib))
    out["all"] = dict(no_margin=summ(g.predicted_gib - g.observed_peak_gib), with_margin=summ(g.gate_value_gib - g.observed_peak_gib))
    return out


def part_c(raw: str) -> dict:
    """Concurrent cells. Predicted wired memory at a telemetry sample = W_idle + sum of F_j over executing requests, where W_idle is
    the most recent sample in the same cell at which no request was executing (it carries ballast, the OS and every other wired
    allocation). Every cell shows a transient of about 4 GiB around its first request, whatever that request's model; the window
    from 1.5 s before the first request to 2 s after it ends is reported separately ("startup") and excluded from the main errors."""
    sets = {"4 GiB wired, all eight policies (27.0.1)": "exp03_heldout_hw/b4_*",
            "5 GiB wired, 0.6 and 0.9 req/s (27.2.1)": "exp03_heldout_hw_b5all/*",
            "corrected controller, 4 GiB (27.2.1)": "exp03_heldout_hw_pacorr/*"}
    out = {}
    allerr, allk, rises, solo = [], [], [], []
    for label, pat in sets.items():
        errs, ks, cells, srise = [], [], 0, []
        for c in sorted(glob.glob(os.path.join(raw, pat))):
            if not os.path.exists(os.path.join(c, "host.csv")):
                continue
            h = pd.read_csv(os.path.join(c, "host.csv"))
            res = [r for r in json.load(open(os.path.join(c, "results.json"))) if r.get("t_start") and r.get("t_end") and not r.get("error")]
            if not res:
                continue
            t = h.t.to_numpy(); w = h.wired.to_numpy() / G
            fp = np.array([F(r["model"], r["n_prompt"], r.get("n_gen_done") or 0, r.get("kv_bits"), r.get("prefill_step")) for r in res])
            st = np.array([r["t_start"] for r in res]); en = np.array([r["t_end"] for r in res]) + 0.5
            act = (t[:, None] >= st[None, :]) & (t[:, None] <= en[None, :])
            k = act.sum(axis=1)
            i0 = int(np.argmin(st)); f0, f1 = st[i0], en[i0] + 2.0
            startup = (t >= f0 - 1.5) & (t <= f1)
            idle = (k == 0) & ~startup
            if idle.sum() < 4:
                continue
            cells += 1
            before = w[t < f0 - 1.5]
            if len(before) and startup.any():
                srise.append(dict(rise=float(w[startup].max() - np.median(before)), first_request_F=float(fp[i0]), model=res[i0]["model"]))
            w_idle = pd.Series(np.where(idle, w, np.nan)).ffill().fillna(float(np.median(w[idle]))).to_numpy()
            pred = w_idle + act.astype(float) @ fp
            m = (k > 0) & ~startup
            errs.append(pred[m] - w[m]); ks.append(k[m])
            one = np.where((k == 1) & ~startup)[0]          # exactly one request executing: the error belongs to that request
            for i in one:
                j = int(np.argmax(act[i])); r = res[j]; ended = en[en < t[i]]
                solo.append(dict(err=float(pred[i] - w[i]), model=NAME[r["model"]], bits=int(r.get("kv_bits") or 16),
                                 step=int(r.get("prefill_step") or 2048), n_prompt=int(r["n_prompt"]),
                                 since_end=float(t[i] - ended.max()) if len(ended) else 1e9))
        if not errs:
            continue
        e = np.concatenate(errs); kk = np.concatenate(ks)
        allerr.append(e); allk.append(kk); rises += srise
        out[label] = dict(cells=cells, all=summ(e), by_k={int(j): summ(e[kk == j]) for j in sorted(set(kk))}, k_ge4=summ(e[kk >= 4]))
    e = np.concatenate(allerr); kk = np.concatenate(allk)
    out["pooled"] = dict(all=summ(e), by_k={int(j): summ(e[kk == j]) for j in sorted(set(kk))}, k_ge4=summ(e[kk >= 4]))
    d = pd.DataFrame(solo)
    d["precision"] = np.where(d.bits >= 16, "16-bit", "8-bit, chunk " + d.step.astype(str))
    d["context"] = pd.cut(d.n_prompt, [0, 1024, 2048, 4096, 1 << 20], labels=["<1K", "1K-2K", "2K-4K", ">=4K"], right=False).astype(str)
    out["single_executing"] = dict(
        note="samples with exactly one executing request, outside the start-up window; the error is attributed to that request",
        all=summ(d.err), by_model={m: summ(g.err) for m, g in d.groupby("model")},
        by_model_precision={f"{m} | {p}": summ(g.err) for (m, p), g in d.groupby(["model", "precision"])},
        by_context={c: summ(g.err) for c, g in d.groupby("context")},
        by_model_context={f"{m} | {c}": summ(g.err) for (m, c), g in d.groupby(["model", "context"])},
        by_time_since_previous_end={b: summ(g.err) for b, g in d.groupby(pd.cut(d.since_end, [0, 1, 2, 5, 1e10], labels=["<1 s", "1-2 s", "2-5 s", ">5 s"]).astype(str))},
        requests_prompt_max=int(d.n_prompt.max()))
    r = pd.DataFrame(rises)
    out["startup_transient"] = dict(cells=int(len(r)), rise_min=round(float(r.rise.min()), 2), rise_median=round(float(r.rise.median()), 2),
                                    rise_max=round(float(r.rise.max()), 2), first_request_F_median=round(float(r.first_request_F.median()), 2),
                                    excess_over_F_median=round(float((r.rise - r.first_request_F).median()), 2))
    return out


def main() -> None:
    raw = sys.argv[1] if len(sys.argv) > 1 else os.path.join(R, "raw")
    out = dict(sign="predicted - measured; negative = under-prediction", A_isolated=part_a(), B_single_target=part_b(), C_concurrent=part_c(raw))
    path = os.path.join(R, "wired_underprediction.json")
    json.dump(out, open(path, "w"), indent=1)
    print(json.dumps(out, indent=1))
    print("->", path)


if __name__ == "__main__":
    main()
