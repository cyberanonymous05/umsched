"""Restates every number added in the Nov 2026 revision, next to its source file (companion to results/PAPER_NUMBERS.md).
Reads results/revision_policy_extras.csv, results/revision_noise.json, results/exp14_summary.json. Writes results/PAPER_NUMBERS_revision.md.
"""
import json, os
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
L = ["# Numbers added in the revision (Amendments 26-27)", "",
     "Regenerate with `python analysis/revision_numbers.py` (needs only the files named below; the per-cell table was computed from results/raw by analysis/revision_policy_extras.py).", ""]
t = pd.read_csv(os.path.join(ROOT, "results", "revision_policy_extras.csv")).set_index("policy")
src = "results/revision_policy_extras.csv"
def row(p, m): return f"{t.loc[p, m+'_diff']:+.3f} [{t.loc[p, m+'_lo']:+.3f}, {t.loc[p, m+'_hi']:+.3f}], lower in {int(t.loc[p, m+'_nlower'])}/5"
L.append("## Metric sensitivity of the held-out hardware comparison (Table X; 80 cells, post hoc)")
for p in t.index:
    if p == "unmanaged":
        L.append(f"- unmanaged levels: SLO offered {t.loc[p,'slo_offered']:.3f}, served {t.loc[p,'slo_served']:.3f}, decode-aware {t.loc[p,'slo_decode']:.3f}, e2e p95 {t.loc[p,'e2e_p95']:.1f} s, {t.loc[p,'goodput_tps']:.1f} tokens/s  _source_: `{src}`")
        continue
    L.append(f"- {p}: SLO offered {row(p,'slo_offered')}; served {row(p,'slo_served')}; decode-aware {row(p,'slo_decode')}; e2e p95 {t.loc[p,'e2e_p95_diff']:+.1f} s; tokens/s {t.loc[p,'goodput_tps_diff']:+.1f}  _source_: `{src}`")
L.append("- controller shed 10 of 601 offered requests (cells seed 12 load 1.5: 9; seed 12 load 1.0: 1); every other policy shed 0  _source_: `results/revision_policy_extras_cells.csv`")
pm = pd.read_csv(os.path.join(ROOT, "results", "revision_permodel_unmanaged.csv"))
for _, r in pm.iterrows():
    L.append(f"- unmanaged stack, {r.model}: decode {r.decode_vs_isolated_median:.2f}x isolated (IQR {r.q25:.2f}-{r.q75:.2f}), {r.tokens_per_s_median:.0f} tokens/s, e2e median {r.e2e_median_s:.1f} s, n={int(r.n)}  _source_: `results/revision_permodel_unmanaged.csv`")
n = json.load(open(os.path.join(ROOT, "results", "revision_noise.json")))
L += ["", "## Baseline repeatability and equivalence margins (post hoc)", f"- calibration rep-to-rep decode difference: {json.dumps(n['calibration']['decode_rep_to_rep'])}; prefill: {json.dumps(n['calibration']['prefill_rep_to_rep'])}  _source_: `results/revision_noise.json`",
      f"- solo no-pressure decode ratios: {json.dumps(n['per_request'])}  _source_: `results/revision_noise.json`",
      f"- 90% interval based smallest symmetric equivalence margins: {json.dumps(n['equivalence_margins'])} (the paper quotes the Amendment 18 intervals, +2.7% and 2.0%)  _source_: `results/revision_noise.json`"]
p = os.path.join(ROOT, "results", "exp14_summary.json")
if os.path.exists(p):
    e = json.load(open(p))
    L += ["", "## System wired memory of the 8-bit KV effect (Amendment 27, exp14)"]
    for m, v in e.items():
        if isinstance(v, dict):
            L.append(f"- {m}: wired peak above baseline fp16 {v['wired_fp16']:.2f}, kv8/2048 {v['wired_kv8']:.2f}, kv8/256 {v['wired_kv8_256']:.2f} GiB; MLX counter {v['mlx_fp16']:.2f}, {v['mlx_kv8']:.2f}, {v['mlx_kv8_256']:.2f}; W1 {v['W1']}, W2 {v['W2']}, W3 {v['W3']}  _source_: `results/exp14_summary.json`")
    L.append(f"- all W1 {e['all_W1']}, all W2 {e['all_W2']}, all W3 {e['all_W3']}")
p15 = os.path.join(ROOT, "results", "exp15_summary.json")
if os.path.exists(p15):
    e15 = json.load(open(p15)); L += ["", "## Repeatability of the isolated baseline and thermal log (Amendment 28, exp15)"]
    for m, v in e15.items():
        if isinstance(v, dict) and "cv_pct" in v:
            L.append(f"- {m}: n={v['n']}, median decode {v['median_ms']} ms, CV {v['cv_pct']}%, worst deviation {v['worst_dev_pct']}%, process-mean range {v['proc_mean_range_pct']}%, T1 {v['T1']}, T2 {v['T2']}  _source_: `results/exp15_summary.json`")
    L.append(f"- thermal: {json.dumps(e15['thermal_states'])} ({e15['thermal_samples']} samples), T3 {e15['T3']}  _source_: `results/exp15_summary.json`")
psw = os.path.join(ROOT, "results", "swapbal_summary.json")
if os.path.exists(psw):
    sw = json.load(open(psw)); L += ["", "## Swappable-ballast sweep (Amendment 29)"]
    for k in ("swappable", "swappable_incompressible"):
        L.append(f"- {k}: worst TTFT ratio to 0 GiB {sw[k]['max_ttft_ratio_vs_ballast0']:.3f}, worst decode ratio {sw[k]['max_decode_ratio_vs_ballast0']:.3f}; vs wired ballast worst (TTFT, decode) ratios {max(c['ttft_vs_wired'] for c in sw[k]['vs_wired']):.3f}, {max(c['dec_vs_wired'] for c in sw[k]['vs_wired']):.3f}  _source_: `results/swapbal_summary.json`")
    L.append(f"- S1 {sw['S1']}, S2 {sw['S2']}, S4 {sw['S4_all_below_13_wired']}; max wired {sw['max_wired_swappable_gib']:.2f} GiB  _source_: `results/swapbal_summary.json`")
pb = os.path.join(ROOT, "results", "b5all_summary.json")
if os.path.exists(pb):
    b5 = json.load(open(pb)); L += ["", "## Policies at 5 GiB of ballast (Amendment 31)"]
    for pol, v in b5["load1_levels"].items():
        dd = v.get("slo_offered_diff")
        L.append(f"- {pol}: SLO 4 GiB {v['slo_4gib']:.3f}, 5 GiB {v['slo_5gib']:.3f}" + (f"; diff to unmanaged {dd[0]:+.3f} [{dd[1]:+.3f}, {dd[2]:+.3f}], lower in {dd[3]}/{dd[4]}" if dd else "") + f"; wired max {v['wired_max']:.2f} GiB  _source_: `results/b5all_summary.json`")
    L.append(f"- guard trips: {json.dumps(b5['aborted_cells'])}; B1 {b5['B1_no_trip']}, B2 {b5['B2_unmanaged_within_0.05_of_4GiB']}, B3 {b5['B3']}, B4 {b5['B4']}, B5 {b5['B5']}  _source_: `results/b5all_summary.json`")
for fn, title in (("exp17_summary.json", "Per-channel key cache in MLX (Amendment 33)"), ("pacorr_summary.json", "Corrected controller at 4 GiB (Amendment 35)"), ("kv_noninferiority_apriori.csv", "A priori MMLU test (Amendment 32)"), ("exp18_summary.json", "First request after swap-out (Amendment 34)"), ("exp20_summary.json", "MLX passkey and ablation (Amendment 38)"), ("exp21_summary.json", "KV quantizer families (Amendment 40)"), ("exp16_chainswap_summary.json", "Chains under swappable ballast (Amendment 41)"), ("swapballast_summary.json", "Policies under swappable ballast (Amendment 42)"), ("sustained_summary.json", "25-minute sustained cell (Amendment 43)"), ("predictor_generalization.json", "Predictor generalization (Amendment 39)"), ("powermetrics_summary.json", "Energy and thermal (Amendment 36)"), ("exp19_iogpu_limit4096.csv", "iogpu.wired_limit_mb 4096 (Amendment 37)"), ("exp19_iogpu_limit6144.csv", "iogpu.wired_limit_mb 6144 (Amendment 37)")):
    pth = os.path.join(ROOT, "results", fn)
    if os.path.exists(pth):
        L += ["", "## " + title, "- " + (open(pth).read().replace("\n", " ")[:1800]) + "  _source_: `results/" + fn + "`"]
pc = os.path.join(ROOT, "results", "exp16_chains_summary.json")
if os.path.exists(pc):
    L += ["", "## Chain workload (Amendment 30)", "- " + json.dumps(json.load(open(pc)))[:1500] + "  _source_: `results/exp16_chains_summary.json`"]
open(os.path.join(ROOT, "results", "PAPER_NUMBERS_revision.md"), "w").write("\n".join(L) + "\n")
print("wrote results/PAPER_NUMBERS_revision.md")
