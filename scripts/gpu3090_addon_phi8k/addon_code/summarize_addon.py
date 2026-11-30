"""Check PREDICTIONS_PHI8K.md (Amendment 54, addendum A) and write OUT/summary_addon.json + OUT/SUMMARY_ADDON.md.
usage: python summarize_addon.py --out OUT --ref REF_FIRST_RUN_DIR"""
from __future__ import annotations

import argparse
import json
import os

import pandas as pd
from scipy.stats import spearmanr

M = "Phi-4-mini-instruct"
# The eight other models' key-channel ratio and base4 dNLL at 8K, from the first 3090 Ti run and Amendments 21/24 (re-checked on the Mac).
OTHER_8K = {"Qwen3-0.6B": (15.0642, 4.2195), "Llama-3.2-1B-Instruct": (2.9107, 0.1103), "Qwen3-1.7B": (13.8702, 3.3374),
            "Qwen3-4B": (7.4108, 0.2240), "Qwen3-8B": (6.8585, -0.0189), "Qwen2.5-1.5B-Instruct": (6.6100, 7.9904),
            "granite-3.3-2b-instruct": (3.7773, 0.0664), "SmolLM3-3B": (3.2051, 0.0313)}
PHI_RATIO = 3.4626          # diag uses 2048-token inputs and is not rerun
FIRST_RUN_SPEARMAN_8K = 0.5333


def rd(d, stem):
    p = os.path.join(d, f"{stem}_{M}.csv")
    return pd.read_csv(p) if os.path.exists(p) else None


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref", required=True)
    a = ap.parse_args()
    t1 = os.path.join(a.out, "t1")
    s, pred = {}, {}
    qn, qp, vn, vp = (rd(t1, x) for x in ("kvq_nll", "kvq_passkey", "kvv_nll", "kvv_passkey"))
    rqn, rvn = rd(a.ref, "kvq_nll"), rd(a.ref, "kvv_nll")
    for name in ("quality", "variants"):
        p = os.path.join(t1, f"fix_stats_{name}.json")
        s[f"fix_stats_{name}"] = json.load(open(p)) if os.path.exists(p) else "missing"

    # P0: 2K unchanged (the fix does nothing below 4096 tokens)
    diffs = []
    if qn is not None and rqn is not None:
        m = qn[qn.ctx == 2048].merge(rqn[rqn.ctx == 2048], on=["ctx", "window", "bits"], suffixes=("", "_ref"))
        diffs += list((m.nll - m.nll_ref).abs()); s["p0_quality_n"] = len(m)
    if vn is not None and rvn is not None:
        m = vn[vn.ctx == 2048].merge(rvn[rvn.ctx == 2048], on=["ctx", "window", "variant"], suffixes=("", "_ref"))
        diffs += list((m.nll - m.nll_ref).abs()); s["p0_variants_n"] = len(m)
    s["p0_max_abs_diff_2k"] = max(diffs) if diffs else None
    pred["P0"] = "no data" if not diffs or len(diffs) != 140 else ("PASS" if max(diffs) <= 0.002 else "FAIL")

    if qn is None or qp is None:
        pred.update({k: "no data" for k in ("P1", "P2", "P3")})
    else:
        e = qn[qn.ctx == 8192]
        n16 = e[e.bits == 16].nll.mean()
        d8 = e[e.bits == 8].d_nll.mean(); d4 = e[e.bits == 4].d_nll.mean()
        pk = qp.groupby("bits").correct.mean()
        s.update(nll16_8k=n16, nll16_2k=qn[(qn.ctx == 2048) & (qn.bits == 16)].nll.mean(), d8_8k=d8, d4_8k=d4,
                 passkey={int(k): float(v) for k, v in pk.items()}, n_windows_8k=int((e.bits == 16).sum()))
        pred["P1"] = "PASS" if (n16 < 3.0 and pk.get(16, 0) >= 0.9) else "FAIL"
        pred["P2"] = "PASS" if (abs(d8) <= 0.05 and pk.get(8, 0) >= pk.get(16, 0) - 0.05) else "FAIL"
        if vn is not None:
            ev = vn[vn.ctx == 8192].groupby("variant").d_nll.mean()
            s["variants_8k"] = {k: float(x) for k, x in ev.items()}
            pred["P3"] = "PASS" if ev.get("kchan", 9) <= 0.15 else "FAIL"
            if d4 > 0.3:                                   # G3 / G5 apply only where base4 dNLL > 0.3
                s["g3_k8v4_removed"] = 1 - ev["k8v4"] / d4; s["g3_k4v8_removed"] = 1 - ev["k4v8"] / d4
                s["g5_sink16_removed"] = 1 - ev["sink16"] / d4
        else:
            pred["P3"] = "no data"
        if vp is not None:
            s["passkey_variants"] = {k: float(x) for k, x in vp.groupby("variant").correct.mean().items()}
        r = [x[0] for x in OTHER_8K.values()] + [PHI_RATIO]
        b = [x[1] for x in OTHER_8K.values()] + [d4]
        s["g2_spearman_8k_corrected"] = float(spearmanr(r, b).statistic)
        s["g2_spearman_8k_first_run"] = FIRST_RUN_SPEARMAN_8K
    s["predictions"] = pred
    json.dump(s, open(os.path.join(a.out, "summary_addon.json"), "w"), indent=1, default=str)
    lines = ["# Addon A (Phi-4-mini 8K with the LongRoPE fix): auto-generated; the authors re-check every number on the Mac", ""]
    lines += [f"- {k}: {v}" for k, v in pred.items()] + ["", "```", json.dumps(s, indent=1, default=str), "```"]
    open(os.path.join(a.out, "SUMMARY_ADDON.md"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
