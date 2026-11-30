"""Summarize exp13 (llama.cpp cross-check, Amendment 15) into the numbers the paper quotes.

Reads results/exp13_llamacpp.csv and the server logs in results/raw/exp13_llamacpp/, writes results/exp13_summary.json.
"Above weights" = KV buffer + compute buffers (GPU, and GPU+CPU), as reported by llama.cpp itself.
Bytes per score element (flash attention off) = increase of the GPU compute buffer from micro-batch 512 to 2048 divided by
heads x 1536 x KV cells, i.e. the cost of each additional element of a materialized score matrix.
"""
from __future__ import annotations

import json
import os
import re

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RAW = os.path.join(ROOT, "results", "raw", "exp13_llamacpp")
HEADS = {"reasoner": 32, "router": 16, "extractor": 32}
NAME = {"reasoner": "Qwen3-4B", "router": "Qwen3-0.6B", "extractor": "Llama-3.2-1B"}
MIB = float(1 << 20)


def cells(model: str) -> int | None:
    for f in sorted(os.listdir(RAW)):
        if f.startswith(model) and f.endswith(".log"):
            m = re.search(r"\(\s*(\d+) cells", open(os.path.join(RAW, f), errors="ignore").read())
            if m:
                return int(m.group(1))
    return None


def main() -> None:
    d = pd.read_csv(os.path.join(ROOT, "results", "exp13_llamacpp.csv"))
    out = {"version": open(os.path.join(RAW, "version.txt")).read().strip().splitlines()[0]}
    for model, g in d.groupby("model"):
        g = g.set_index(["fa", "kv", "ub"])
        r = {"name": NAME[model], "kv_cells": cells(model)}
        ok = g[g.started == True]  # noqa: E712
        get = lambda fa, kv, ub, col: float(ok.loc[(fa, kv, ub), col])
        r["kv_mib_f16"] = get("on", "f16", 512, "kv_MTL0_mib")
        r["kv_mib_q8"] = get("on", "q8_0", 512, "kv_MTL0_mib")
        r["kv_change_pct"] = 100 * (r["kv_mib_q8"] / r["kv_mib_f16"] - 1)
        for ub in (512, 2048):
            gpu = {kv: get("on", kv, ub, "kv_MTL0_mib") + get("on", kv, ub, "compute_MTL0_mib") for kv in ("f16", "q8_0")}
            tot = {kv: gpu[kv] + get("on", kv, ub, "compute_CPU_mib") for kv in ("f16", "q8_0")}
            r[f"ub{ub}"] = dict(gpu_above_weights_mib=gpu, gpu_change_pct=100 * (gpu["q8_0"] / gpu["f16"] - 1),
                                all_above_weights_mib=tot, all_change_pct=100 * (tot["q8_0"] / tot["f16"] - 1),
                                compute_mtl_mib={kv: get("on", kv, ub, "compute_MTL0_mib") for kv in ("f16", "q8_0")},
                                ttft_ratio_q8=get("on", "q8_0", ub, "ttft_s") / get("on", "f16", ub, "ttft_s"),
                                decode_ratio_q8=get("on", "q8_0", ub, "decode_ms") / get("on", "f16", ub, "decode_ms"))
        c512, c2048 = get("off", "f16", 512, "compute_MTL0_mib"), get("off", "f16", 2048, "compute_MTL0_mib")
        r["fa_off_compute_mib"] = {"512": c512, "2048": c2048}
        if r["kv_cells"]:
            r["fa_off_bytes_per_added_score"] = (c2048 - c512) * MIB / (HEADS[model] * (2048 - 512) * r["kv_cells"])
        refused = g[(g.started == False)]  # noqa: E712
        r["fa_off_q8_refused"] = bool(len(refused) and refused.refused.all())
        wired = {}
        for (fa, kv, ub), row in ok.iterrows():
            metal = (row.get("model_MTL0_mib", 0) + row.get("kv_MTL0_mib", 0) + row.get("compute_MTL0_mib", 0)) / 1024
            wired[f"fa{fa}_{kv}_ub{ub}"] = dict(metal_buffers_gib=metal, d_wired_idle_gib=row.d_wired_idle_gib,
                                                d_wired_req_peak_gib=row.d_wired_req_peak_gib,
                                                d_wired_after_req_gib=row.d_wired_after_req_gib,
                                                idle_over_buffers=row.d_wired_idle_gib / metal)
        r["wired"] = wired
        r["idle_over_buffers_range"] = [min(v["idle_over_buffers"] for v in wired.values()), max(v["idle_over_buffers"] for v in wired.values())]
        out[model] = r
        print(f"{NAME[model]}: KV {r['kv_mib_f16']:.0f} -> {r['kv_mib_q8']:.0f} MiB ({r['kv_change_pct']:+.1f}%); "
              f"GPU above weights {r['ub512']['gpu_change_pct']:+.1f}% (512), {r['ub2048']['gpu_change_pct']:+.1f}% (2048); "
              f"TTFT x{r['ub512']['ttft_ratio_q8']:.2f}/x{r['ub2048']['ttft_ratio_q8']:.2f}; decode x{r['ub512']['decode_ratio_q8']:.2f}/x{r['ub2048']['decode_ratio_q8']:.2f}; "
              f"FA-off compute {c512:.0f} -> {c2048:.0f} MiB = {r.get('fa_off_bytes_per_added_score', float('nan')):.2f} B/score; "
              f"q8 V without FA refused: {r['fa_off_q8_refused']}; idle wired / GPU buffers {r['idle_over_buffers_range'][0]:.2f}-{r['idle_over_buffers_range'][1]:.2f}")
    json.dump(out, open(os.path.join(ROOT, "results", "exp13_summary.json"), "w"), indent=1)
    print("-> results/exp13_summary.json")
    # LaTeX rows for the paper's llama.cpp table (pasted by scripts/sync_paper_tables.py)
    rows = []
    for model in [m for m in ("router", "extractor", "reasoner") if m in set(d.model)]:
        g = d[d.model == model]
        first = True
        for fa, kv in (("on", "f16"), ("on", "q8_0"), ("off", "f16"), ("off", "q8_0")):
            for ub in (512, 2048):
                x = g[(g.fa == fa) & (g.kv == kv) & (g.ub == ub)]
                if x.empty:
                    continue
                x = x.iloc[0]
                lab = NAME[model] if first else ""
                first = False
                att = "fused" if fa == "on" else "non-fused"
                kvn = "q8\\_0" if kv == "q8_0" else "f16"
                if not bool(x.started):
                    rows.append(f"{lab} & {att} & {kvn} & {ub} & \\multicolumn{{4}}{{c}}{{refused by llama.cpp}}\\\\")
                    continue
                rows.append(f"{lab} & {att} & {kvn} & {ub} & {x.kv_MTL0_mib:.0f} & {x.compute_MTL0_mib:.0f} & {x.ttft_s:.2f} & {x.decode_ms:.1f}\\\\")
    open(os.path.join(ROOT, "results", "exp13_table_rows.tex"), "w").write("\n".join(rows) + "\n")
    print("-> results/exp13_table_rows.tex")


if __name__ == "__main__":
    main()
