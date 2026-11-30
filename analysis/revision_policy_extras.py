"""Revision-round analysis of the held-out hardware comparison (reviewer requests R3, R4, R5, R8).

Adds to Table 8, from the same raw cells, with no new hardware runs:
  slo_offered   the paper's SLO (errors, shed and never-completed requests count as violations)
  slo_served    SLO among requests that were actually served (a policy cannot look bad here merely by shedding)
  slo_decode    TTFT SLO and mean decode time per token <= 3x the isolated decode time (decode-aware SLO)
  e2e_p50/p95   end-to-end request latency of served requests
  goodput_tps   generated tokens per second of served requests over the cell span (aggregate throughput)
  served_frac   served / offered
Paired over seeds (loads averaged within a seed), t intervals (five seeds), as in the main text.
Cells: same composition as analysis/sensitivity_slo.py. Output: results/revision_policy_extras.csv, .md
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "analysis"))
from sensitivity_slo import cell_dirs  # noqa: E402
from umsched.policies import PREFILL_TPS, SLO_TTFT_S  # noqa: E402

CAL = json.load(open(os.path.join(ROOT, "results", "calibration.json")))["models"]


def iso_dec_ms(model, ctx):
    d = CAL[model]["dec_ms_at_ctx"]
    xs = sorted(int(k) for k in d)
    return float(np.interp(ctx, xs, [d[str(x)] for x in xs]))


def cell(p):
    m = json.load(open(os.path.join(p, "meta.json"))); res = json.load(open(os.path.join(p, "results.json")))
    off = max(1, m.get("n_requests", len(res)))
    ok = [r for r in res if not r["error"] and r["t_first"]]
    ttft_ok = [r for r in ok if (r["t_first"] - r["t_arrival"]) <= max(SLO_TTFT_S[r["model"]], 3.0 * r["n_prompt"] / PREFILL_TPS[r["model"]])]
    def dec_ok(r):
        n = len(r["tok_t"])
        if n < 2:
            return True
        per = 1e3 * (r["t_end"] - r["t_first"]) / (n - 1)
        return per <= 3.0 * iso_dec_ms(r["model"], r["n_prompt"])
    both = [r for r in ttft_ok if dec_ok(r)]
    e2e = np.array([r["t_end"] - r["t_arrival"] for r in ok]) if ok else np.array([np.nan])
    span = max(1e-6, max((r["t_end"] for r in res), default=0) - min((r["t_arrival"] for r in res), default=0))
    return dict(policy=m["policy"], seed=m["seed"], load=m["load"], offered=off, served=len(ok),
                shed=sum(r["error"] == "shed" for r in res),
                slo_offered=len(ttft_ok) / off, slo_served=len(ttft_ok) / max(1, len(ok)), slo_decode=len(both) / off,
                served_frac=len(ok) / off, e2e_p50=float(np.nanpercentile(e2e, 50)), e2e_p95=float(np.nanpercentile(e2e, 95)),
                goodput_tps=sum(len(r["tok_t"]) for r in ok) / span)


def main():
    d = pd.DataFrame([cell(p) for p in cell_dirs()])
    metrics = ["slo_offered", "slo_served", "slo_decode", "served_frac", "e2e_p50", "e2e_p95", "goodput_tps"]
    per_seed = d.groupby(["policy", "seed"])[metrics].mean().reset_index()   # loads averaged within a seed
    rows = []
    base = per_seed[per_seed.policy == "unmanaged"].set_index("seed")
    for pol, g in per_seed.groupby("policy"):
        g = g.set_index("seed")
        row = dict(policy=pol, n_seeds=len(g))
        for mt in metrics:
            row[mt] = g[mt].mean()
            if pol != "unmanaged":
                diff = (g[mt] - base[mt]).dropna().to_numpy()
                n = len(diff); mu = diff.mean(); se = diff.std(ddof=1) / np.sqrt(n) if n > 1 else np.nan
                tq = stats.t.ppf(0.975, n - 1) if n > 1 else np.nan
                row[mt + "_diff"] = mu; row[mt + "_lo"] = mu - tq * se; row[mt + "_hi"] = mu + tq * se
                row[mt + "_nlower"] = int((diff < 0).sum())
        rows.append(row)
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(ROOT, "results", "revision_policy_extras.csv"), index=False)
    d.to_csv(os.path.join(ROOT, "results", "revision_policy_extras_cells.csv"), index=False)
    pd.set_option("display.width", 250, "display.max_columns", 40)
    show = ["policy", "n_seeds"] + [m for m in metrics]
    print(t[show].round(3).to_string(index=False))
    print()
    for mt in ("slo_offered", "slo_served", "slo_decode", "served_frac", "goodput_tps", "e2e_p95"):
        print(mt, "diff vs unmanaged [95% t CI], seeds lower:")
        for _, r in t[t.policy != "unmanaged"].iterrows():
            print(f"  {r.policy:24s} {r[mt+'_diff']:+.3f} [{r[mt+'_lo']:+.3f}, {r[mt+'_hi']:+.3f}]  lower in {int(r[mt+'_nlower'])}/{int(r.n_seeds)}")


def per_model_unmanaged():
    """Per-model decode slowdown and generation rate inside the unmanaged stack (reviewer 5: inter-model interference)."""
    res = {}
    for p in cell_dirs():
        m = json.load(open(os.path.join(p, "meta.json")))
        if m["policy"] != "unmanaged":
            continue
        for r in json.load(open(os.path.join(p, "results.json"))):
            if r["error"] or not r["t_first"] or len(r["tok_t"]) < 4:
                continue
            per = 1e3 * (r["t_end"] - r["t_first"]) / (len(r["tok_t"]) - 1)
            res.setdefault(r["model"], []).append((per / iso_dec_ms(r["model"], r["n_prompt"]), 1e3 / per, r["t_end"] - r["t_arrival"]))
    rows = []
    for k, v in res.items():
        a = np.array(v)
        rows.append(dict(model=k, n=len(a), decode_vs_isolated_median=np.median(a[:, 0]), q25=np.percentile(a[:, 0], 25), q75=np.percentile(a[:, 0], 75),
                         tokens_per_s_median=np.median(a[:, 1]), e2e_median_s=np.median(a[:, 2])))
    out = pd.DataFrame(rows)
    out.to_csv(os.path.join(ROOT, "results", "revision_permodel_unmanaged.csv"), index=False)
    print(out.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
    per_model_unmanaged()
