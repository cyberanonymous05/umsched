"""Regenerate every quantitative claim used in the paper directly from results/, so each can be checked line by line.

Writes results/PAPER_NUMBERS.md. Anything the paper states that does not appear here is unsourced and must be removed.
"""
from __future__ import annotations

import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
sys.path.insert(0, os.path.join(ROOT, "analysis"))
from stats import paired_by_seed  # noqa: E402

R = os.path.join(ROOT, "results")
L: list[str] = ["# Paper numbers, regenerated from results/", "",
                "Each line: claim -> value -> source file. Regenerate with `python analysis/paper_numbers.py`.", ""]


def sec(t):
    L.append(f"\n## {t}\n")


def line(k, v, src):
    L.append(f"- **{k}**: {v}  \n  _source_: `{src}`")


def amendments_18_19() -> None:
    """Numbers added by Amendments 18 (shielding robustness) and 19/19b (wired crash model). Needs only derived files, so
    `python analysis/paper_numbers.py --addendum` can refresh this block of PAPER_NUMBERS.md without results/raw."""
    sec("Shielding robustness and coverage (Sec. IV; POST HOC, Amendment 18)")
    ps = json.load(open(os.path.join(R, "pooled_shielding_summary.json")))
    ta = ps["within_family_all"]["terms"]
    line("all-request pressure terms (read as confounding, not interpreted)",
         f"warning {ta['press_warn']['pct']:+.1f}% [{ta['press_warn']['lo']:+.1f}, {ta['press_warn']['hi']:+.1f}], "
         f"critical {ta['press_crit']['pct']:+.1f}% [{ta['press_crit']['lo']:+.1f}, {ta['press_crit']['hi']:+.1f}] (critical in {ps['pct_requests_crit']:.1f}% of requests)",
         "results/pooled_shielding_summary.json")
    sr = json.load(open(os.path.join(R, "shielding_robustness.json")))
    w = sr["S2_cell_fixed_effects"]["terms"]["press_warn"]
    line("S2 cell fixed effects, solo warning", f"{w['pct']:+.2f}% [{w['lo']:+.2f}, {w['hi']:+.2f}], {sr['S2_cell_fixed_effects']['cells']} cells, "
         f"{sr['S2_cell_fixed_effects']['requests']} solo decodes", "results/shielding_robustness.json (analysis/shielding_robustness.py)")
    p3 = sr["S3_stratified_permutation"]
    line("S3 stratified permutation", f"observed {p3['observed_pct']:+.2f}%, one-sided p = {p3['p_one_sided']} ({p3['strata']} strata, {p3['permutations']} permutations)", "same")
    e5 = sr["S5_equivalence"]["terms"]
    line("S5 equivalence margin +-5%", f"warning 90% CI [{e5['press_warn']['ci90'][0]:+.2f}, {e5['press_warn']['ci90'][1]:+.2f}]; "
         f"critical 90% CI [{e5['press_crit']['ci90'][0]:+.2f}, {e5['press_crit']['ci90'][1]:+.2f}]; equivalent: {sr['S5_equivalence']['P5_pass']}", "same")
    b1 = sr["S1_dose_response_wired"]["bins"]
    line("S1 solo-decode median ratio by peak wired band (GiB)", "; ".join(f"{k}: {v['median']:.3f} (n={v['n']})" if "median" in v else f"{k}: n={v['n']} (not evaluated)" for k, v in b1.items()), "same")
    t4 = sr["S4_tail_p95"]
    line("S4 tail: p95 ratio, pressure over normal", f"{t4['p95_ratio_pressure_over_normal']:.3f} [{t4['lo']:.3f}, {t4['hi']:.3f}] ({t4['n_pressure']} vs {t4['n_normal']} decodes)", "same")
    s6 = sr["S6_high_wired_cells"]
    line("S6 coverage at high wired memory", f"cells >=13 GiB: {s6['by_threshold']['>=13']['cells']}; >=14: {s6['by_threshold']['>=14']['cells']} ({s6['by_threshold']['>=14']['requests']} requests); "
         f">=14.5: {s6['by_threshold']['>=14.5']['cells']} ({s6['by_threshold']['>=14.5']['requests']} requests); highest completed {s6['highest_wired_in_a_completed_cell']} GiB", "same")

    sec("Wired-memory crash model in the simulator (Sec. VII; SIMULATION, Amendments 19/19b)")
    wc = json.load(open(os.path.join(R, "wired_sim_calibration.json")))
    line("fitted executing-wired scale s (fitted ONLY on 5 unmanaged cells, load 1.0, ballast 4)", f"{wc['s_fit']}; uncalibrated error on those cells {wc['uncalibrated_on_fit_cells']['mean_signed_error']:+.2f} GiB",
         "results/wired_sim_calibration.json (analysis/validate_wired_sim.py)")
    for k, v in wc.items():
        if k.startswith("V") and isinstance(v, dict):
            line(f"{k} (pre-registered limits: mean signed within +-0.5, mean abs <= 0.75 GiB)",
                 f"{v['cells']} cells; mean signed {v['mean_signed_error']:+.3f}, mean abs {v['mean_abs_error']:.3f} GiB; passes: {v['passes']}; uncalibrated mean {v['uncalibrated_s1']['mean_signed_error']:+.2f}", "same")
    line("all validation sets pass", str(wc["all_validation_sets_pass"]) + " -> the wired-crash simulation is not used quantitatively", "same")
    sec("Second platform: rotating-window replication on Linux / NVIDIA / MLX CUDA backend (Sec. V-E; Amendment 20; NOT an Apple device)")
    wr = json.load(open(os.path.join(R, "second_platform", "window_replication.json")))
    for m, v in wr["models"].items():
        line(f"{v['name']}: window NLL here vs Mac; fixed; stock excess", f"r(full)={v['full_corr']:.4f}; window {v['here']['window']:.3f} vs {v['mac']['window']:.3f} ({v['window_diff']:+.3f}); "
             f"fixed {v['here']['window_fixed']:.3f} vs {v['mac']['window_fixed']:.3f} ({v['window_fixed_diff']:+.3f}); excess {v['here']['stock_excess']:+.3f} vs {v['mac']['stock_excess']:+.3f}",
             "results/second_platform/window_replication.json (analysis/second_platform_window.py)")
    line("R5 one-token prefill minus fixed window (Llama-3.2-1B, windows 0/4/8/12/16)", f"mean {wr['R5']['R5_onetoken_minus_fixed_here']['mean']:+.4f}, max |d| {wr['R5']['R5_onetoken_minus_fixed_here']['max_abs']:.4f}", "same")
    line("pre-registered predictions P0, R1-R5", str(wr["predictions"]), "same")
    sec("Independent re-implementation of the KV-quality experiments (Sec. V-A; Amendment 21; PyTorch, RTX 3090, bf16 weights)")
    kq = json.load(open(os.path.join(R, "second_platform", "kv_quality_replication.json")))
    line("predictions Q0-Q6", str(kq["predictions"]), "results/second_platform/kv_quality_replication.json (analysis/second_impl_kv_quality_summary.py)")
    c8 = [v for v in kq["nll"].values() if v["bits"] == 8]; c4 = [v for v in kq["nll"].values() if v["bits"] == 4]
    line("8-bit |dNLL| max / upper 95% bound max", f"{max(abs(v['dnll']) for v in c8):.3f} / {max(v['hi'] for v in c8):.3f}", "same")
    line("4-bit dNLL at 8K here (Mac)", "; ".join(f"{v['model']} {v['dnll']:+.3f} ({v['mac']:+.3f})" for v in c4 if v["ctx"] == 8192), "same")
    line("4-bit ratio here/Mac over 8 cells", f"{min(kq['q4_ratio_to_mac']):.2f}-{max(kq['q4_ratio_to_mac']):.2f}; smallest lower bound {min(v['lo'] for v in c4):.3f}", "same")
    line("MMLU diff8 / diff4 here (Mac diff4)", "; ".join(f"{m} {v['diff8']:+.3f} / {v['diff4']:+.3f} (p4 {v['p4']:.3f}) ({v['mac_diff4']:+.3f})" for m, v in kq["mmlu"].items()), "same")
    line("passkey accuracy at 8K, 16/8/4 bit (n=40; NO Mac counterpart)", "; ".join(f"{m} {v['acc16']:.3f}/{v['acc8']:.3f}/{v['acc4']:.3f}" for m, v in kq["passkey"].items()), "same")
    sec("Why 4-bit KV collapses; per-channel keys (Sec. V-A; Amendment 24; PyTorch, bf16 weights)")
    kv = json.load(open(os.path.join(R, "second_platform", "kv_variants.json")))
    line("predictions M1-M5, D1", str(kv["predictions"]), "results/second_platform/kv_variants.json (analysis/second_impl_kv_variants_summary.py)")
    for m in ("Qwen3-0.6B", "Qwen3-1.7B", "Llama-3.2-1B-Instruct", "Qwen3-4B"):
        r = kv["nll"][f"{m}|8192"]
        line(f"{m} dNLL at 8K: baseline 4-bit | k4v8 | k8v4 | sink16 | kchan", " | ".join(f"{r[k]['mean']:+.3f}" for k in ("base4", "k4v8", "k8v4", "sink16", "kchan")), "same")
    line("key-channel outlier ratio (largest/median per-channel max |key|)", "; ".join(f"{m} {v:.1f}" for m, v in kv["key_outlier_ratio"].items()), "same")
    line("passkey /40 at 8K (k4v8, k8v4, sink16, kchan)", "; ".join(f"{m} {v['k4v8']}, {v['k8v4']}, {v['sink16']}, {v['kchan']}" for m, v in kv["passkey"].items()), "same")
    cc = json.load(open(os.path.join(R, "sim_vs_hw_concurrency.json")))
    line("Amendment 25: simulator vs hardware concurrency (REJECTED hypothesis)", f"X1 {cc['X1']['frac_sim_below']:.2f} of edf_cap2 cells below (needed 0.70); X2 mean diff {cc['X2']['mean_diff']:+.3f}; X3 Spearman {cc['X3']['spearman']:.2f} (p {cc['X3']['p']:.2f}, n={cc['X3']['n']})", "results/sim_vs_hw_concurrency.json (analysis/sim_vs_hw_concurrency.py)")
    sec("Wired-model cross-validation (Sec. VII; SIMULATION; Amendment 22) and statistics audit (Sec. III-F)")
    cv = json.load(open(os.path.join(R, "wired_model_cv.json")))
    line("leave-one-policy-out pooled held-out error (80 cells)", f"M1 signed {cv['pooled_M1']['mean_signed']:+.3f}, abs {cv['pooled_M1']['mean_abs']:.3f}; M2 (per-process overhead) signed {cv['pooled_M2']['mean_signed']:+.3f}, abs {cv['pooled_M2']['mean_abs']:.3f}; fitted c0 = "
         + ", ".join(f"{v['M2']['c0']:.2f}" for v in cv["folds"].values()), "results/wired_model_cv.json (analysis/wired_model_cv.py)")
    sa = json.load(open(os.path.join(R, "stats_audit.json")))
    line("percentile-bootstrap coverage of a nominal 95% interval", "; ".join(f"n={c['n']}: bootstrap {c['percentile_bootstrap']:.3f}, t {c['t_interval']:.3f}" for c in sa["coverage_of_nominal_95pct"]), "results/stats_audit.json (analysis/stats_audit.py)")
    line("t 95% intervals, Table VI rows", "; ".join(f"{r['policy']} [{r['t95_lo']:+.3f}, {r['t95_hi']:+.3f}]" for r in sa["table_vi_t_intervals"]), "same")
    from experiments.sim_wired_crash import model_check
    mc = model_check()
    line("W0: wired model vs the two representable panics", f"panic 1 {mc['panic1']['predicted']} vs 14.89 ({mc['panic1']['error']:+.2f}); panic 3 {mc['panic3']['predicted']} vs 14.88 ({mc['panic3']['error']:+.2f}); k = {mc['k']}",
         "experiments/sim_wired_crash.py --check (results/exp12_wired_accounting.csv)")


def main() -> None:
    if "--addendum" in sys.argv:
        amendments_18_19()
        path = os.path.join(R, "PAPER_NUMBERS.md")
        text = open(path).read()
        a, b = "<!-- BEGIN AMENDMENTS 18-19 -->", "<!-- END AMENDMENTS 18-19 -->"
        if a in text:
            text = text[:text.index(a)].rstrip() + "\n"
        open(path, "w").write(text + f"\n{a}\n" + "\n".join(L[4:]) + f"\n{b}\n")
        print("refreshed the Amendments 18-19 block in", path)
        return
    sec("Device and runtime (Sec. III)")
    di = json.load(open(os.path.join(R, "device_info.json")))
    line("device", f"{di['device_name']}, {di['memory_gib']:.0f} GiB, macOS {di['macos']} build {di['build']}; MLX {di['mlx']}, mlx-lm {di.get('mlx_lm')}; "
         f"max recommended working set {di['max_recommended_working_set_gib']:.2f} GiB; {di.get('llama_cpp')}", "results/device_info.json (scripts/record_device_info.py)")

    sec("Calibration (Table I)")
    cal = json.load(open(os.path.join(R, "calibration.json")))["models"]
    for m, c in cal.items():
        line(m, f"weights {c['weights_gb']:.2f} GiB, prefill {c['prefill_tps']:.0f} tok/s, "
                f"decode@2K {c['dec_ms_at_ctx']['2048']:.1f} ms, workspace {c['workspace_gb']:.2f} GiB", "results/calibration.json")

    sec("Gate 1: shielding and abrupt failure (Sec. IV)")
    g = pd.read_csv(os.path.join(R, "gate1_aggregate.csv"))
    for ctx in sorted(g.ctx.unique()):
        sub = g[(g.ctx == ctx) & (g.ballast_gib <= 5)]
        line(f"ballast 0-5 GiB, ctx {ctx}", f"TTFT {sub.ttft.min()/1e3:.2f}-{sub.ttft.max()/1e3:.2f} s, "
             f"decode {sub.dec.min():.1f}-{sub.dec.max():.1f} ms/token, swap peak <= {sub.swap.max():.2f} GiB", "results/gate1_aggregate.csv")
    b6 = g[(g.ballast_gib == 6) & (g.ctx == 16384)]
    b0 = g[(g.ballast_gib == 0) & (g.ctx == 16384)]
    if len(b6):
        line("ballast 6 GiB, ctx 16K", f"TTFT {b6.ttft.iloc[0]/1e3:.1f} s ({100*(b6.ttft.iloc[0]/b0.ttft.iloc[0]-1):+.0f}% vs ballast 0), "
             f"decode mean {b6.dec.iloc[0]:.1f} ms, max {b6.decmax.iloc[0]:.0f} ms", "results/gate1_aggregate.csv")
    pooled = pd.read_csv(os.path.join(R, "pooled_shielding.csv"))
    g1 = pooled[pooled.run.str.contains("gate1_degraded|esc_b|cliff_uncensored") & (pooled.ballast <= 5)]
    line("single-target sweep, ballast 0-5 GiB: minimum available RAM", f"{g1.avail_min_gib.min():.2f} GiB", "results/pooled_shielding.csv (runs exp01_gate1_degraded, exp01_esc_b*, exp01_cliff_uncensored)")
    fit = json.load(open(os.path.join(R, "overcommit_fit.json")))
    line("rho of failed four-model cells (analytic, 16-bit KV assumed)", "; ".join(f"{x['cell']} {x['rho']:.2f}" for x in fit["failures"]) or "none",
         "results/overcommit_fit.json")
    L.append("  _note_: b5_c16384 is the 8-bit-KV recipe panic; its rho assumes 16-bit KV and omits the 8-bit prefill transient, so the paper reports no rho for it (Table II).")
    kf = json.load(open(os.path.join(R, "known_failures.json")))
    line("kernel panics", f"{len(kf)}: " + "; ".join(f"{k['experiment']} ballast {k['ballast_gib']} ctx {k['ctx']} "
         f"wired {k['wired_gib_at_panic']:.2f} GiB" + (f" rho {k['rho_predicted']:.2f}" if "rho_predicted" in k else "") for k in kf),
         "results/known_failures.json")

    sec("Pooled shielding over all hardware requests (Sec. IV, Fig. 2; observational, Amendment 13)")
    ps = json.load(open(os.path.join(R, "pooled_shielding_summary.json")))
    src = "results/pooled_shielding_summary.json (analysis/pooled_shielding.py)"
    line("coverage", f"{ps['requests']:,} requests, {ps['cells']} cells, {ps['runs']} runs; warning-level pressure in "
         f"{ps['pct_requests_warn']:.1f}% of requests, critical in {ps['pct_requests_crit']:.1f}%; swap-out up to "
         f"{ps['max_swapout_pages_s']:,.0f} pages/s; available RAM down to {ps['min_avail_gib']:.2f} GiB; wired up to {ps['max_wired_gib']:.2f} GiB", src)
    oc = ps["one_concurrent_multiplier"]
    line("one concurrent request multiplies decode time by", f"{oc['est']:.2f} (95% CI {oc['lo']:.2f}-{oc['hi']:.2f})", src)
    sb = ps["solo_median_by_swapout"]
    line("solo decodes", f"n={ps['solo_n']:,} in {ps['solo_cells']} cells; median ratio {sb['none']['median']:.3f} with no swap-out (n={sb['none']['n']:,}), "
         f"{sb['>5000/s']['median']:.3f} above 5,000 pages/s (n={sb['>5000/s']['n']})", src)
    fe = ps["within_family_solo"]
    t = fe["terms"]
    line("solo, within-family fixed effects", f"{fe['families']} families, {fe['requests']:,} requests: warning {t['press_warn']['pct']:+.1f}% "
         f"({t['press_warn']['lo']:+.1f} to {t['press_warn']['hi']:+.1f}%), critical {t['press_crit']['pct']:+.1f}% "
         f"({t['press_crit']['lo']:+.1f} to {t['press_crit']['hi']:+.1f}%), swap-out {t['swap_k']['pct']:+.2f}% per 1,000 pages/s; "
         f"per family ({len(fe['per_family_pct'])} with >= 20 decodes per condition) {min(fe['per_family_pct']):+.1f}% to {max(fe['per_family_pct']):+.1f}%", src)
    ta = ps["within_family_all"]["terms"]
    line("all requests, within-family, concurrency modelled", f"warning {ta['press_warn']['pct']:+.1f}%, critical {ta['press_crit']['pct']:+.1f}%, "
         f"swap-out {ta['swap_k']['pct']:+.2f}% per 1,000 pages/s", src)
    rb = ps.get("robustness")
    if rb:
        th = rb["by_solo_threshold"]
        line("robustness of the solo warning effect", "by solo threshold " + ", ".join(f"<{k}: {v:+.2f}%" for k, v in th.items()) +
             f"; leave one family out {rb['leave_one_family_out']['min']:+.2f}% to {rb['leave_one_family_out']['max']:+.2f}%", src)
    line("prefill", f"warning {ps['prefill_pct_warn']['pct']:+.1f}% ({ps['prefill_pct_warn']['lo']:+.1f} to {ps['prefill_pct_warn']['hi']:+.1f}%); "
         f"{ps['prefill_pct_per_1000_swapout']:+.2f}% per 1,000 pages/s swap-out, i.e. {100*((1+ps['prefill_pct_per_1000_swapout']/100)**10-1):+.0f}% at 10,000 pages/s", src)

    gv = pd.read_csv(os.path.join(R, "gate_validation.csv"))
    ok = gv[~gv.panic]
    srcg = "results/gate_validation.csv (analysis/gate_validation.py)"
    line("highest wired without a panic", f"{ok.observed_peak_gib.max():.2f} GiB ({ok.loc[ok.observed_peak_gib.idxmax(), 'run']}/{ok.loc[ok.observed_peak_gib.idxmax(), 'cell']}, "
         f"completed={bool(ok.loc[ok.observed_peak_gib.idxmax(), 'completed'])}); highest in a completed cell {ok[ok.completed].observed_peak_gib.max():.2f} GiB", srcg)
    line("safety gate, retrospective", f"{len(ok)} single-target cells; prediction error median {ok.error_gib.median():+.2f} GiB, min {ok.error_gib.min():+.2f}, max {ok.error_gib.max():+.2f}; "
         f"refuses {int(ok.refused.sum())} cells that ran without a panic (observed {ok[ok.refused].observed_peak_gib.min():.2f}-{ok[ok.refused].observed_peak_gib.max():.2f} GiB); "
         f"admits all cells below {ok[ok.refused].observed_peak_gib.min():.2f} GiB", srcg)
    pn = gv[gv.panic]
    line("safety gate on the panic configurations", "; ".join(f"{r.cell}: predicted {r.predicted_gib:.2f} GiB vs observed {r.observed_peak_gib:.2f} "
         f"(under-prediction {r.observed_peak_gib - r.predicted_gib:.2f}), refused={r.refused}" for r in pn.itertuples()), srcg)

    sec("Who wires the memory (Sec. IV-C, Table II; exp12, Amendment 14)")
    w = pd.read_csv(os.path.join(R, "exp12_wired_accounting.csv"))
    src12 = "results/exp12_wired_accounting.csv (experiments/exp12_wired_accounting.py)"
    line("idle and after-request wired increase, all runs", f"max |delta| after load {w.d_wired_loaded_gib.abs().max():.3f} GiB, "
         f"5 s after request {w.d_wired_settled_gib.abs().max():.3f} GiB, after exit {w.d_wired_after_exit_gib.abs().max():.3f} GiB", src12)
    for (m, c), g in w.groupby(["model", "cond"]):
        line(f"{m} / {c}", f"during request +{g.d_wired_gen_peak_gib.min():.2f} to +{g.d_wired_gen_peak_gib.max():.2f} GiB; MLX peak {g.mlx_peak_gib.mean():.2f} GiB; "
             f"TTFT {g.ttft_s.mean():.3f} s; decode {g.decode_ms.mean():.2f} ms", src12)
    for m in w.model.unique():
        a, b = w[(w.model == m) & (w.cond == "default")], w[(w.model == m) & (w.cond == "nolimit")]
        line(f"{m}: default vs limit disabled", f"TTFT x{a.ttft_s.mean() / b.ttft_s.mean():.3f}, decode x{a.decode_ms.mean() / b.decode_ms.mean():.3f}", src12)
    import glob as _g
    bl = [json.load(open(f))["parent_baseline"] / 2**30 for f in _g.glob(os.path.join(R, "raw", "exp12_wired", "*.json"))]
    line("idle system wired memory before each exp12 run", f"median {np.median(bl):.2f} GiB (range {min(bl):.2f}-{max(bl):.2f}, n={len(bl)})", "results/raw/exp12_wired/*.json")
    line("wired excess over MLX peak", f"{(w.d_wired_gen_peak_gib - w.mlx_peak_gib).min():+.2f} to {(w.d_wired_gen_peak_gib - w.mlx_peak_gib).max():+.2f} GiB", src12)
    if os.path.exists(os.path.join(R, "exp13_summary.json")):
        sec("Second runtime: llama.cpp (Sec. V-D, Table V; exp13, Amendment 15)")
        ls = json.load(open(os.path.join(R, "exp13_summary.json")))
        src13 = "results/exp13_summary.json (analysis/llamacpp_summary.py; raw logs in results/raw/exp13_llamacpp/)"
        line("version", ls["version"], src13)
        for m in ("router", "extractor", "reasoner"):
            if m not in ls:
                continue
            r = ls[m]
            line(f"{r['name']}: KV buffer f16 -> q8_0", f"{r['kv_mib_f16']:.0f} -> {r['kv_mib_q8']:.0f} MiB ({r['kv_change_pct']:+.1f}%)", src13)
            line(f"{r['name']}: GPU memory above weights, q8_0 vs f16 (fused attention)",
                 f"{r['ub512']['gpu_change_pct']:+.1f}% (chunk 512), {r['ub2048']['gpu_change_pct']:+.1f}% (chunk 2048); "
                 f"TTFT x{r['ub512']['ttft_ratio_q8']:.2f} / x{r['ub2048']['ttft_ratio_q8']:.2f}; decode x{r['ub512']['decode_ratio_q8']:.2f} / x{r['ub2048']['decode_ratio_q8']:.2f}", src13)
            line(f"{r['name']}: non-fused compute buffer", f"{r['fa_off_compute_mib']['512']:.0f} MiB (512) -> {r['fa_off_compute_mib']['2048']:.0f} MiB (2048); "
                 f"{r.get('fa_off_bytes_per_added_score', float('nan')):.2f} bytes per added score element; q8_0 V without fused attention refused: {r['fa_off_q8_refused']}", src13)
            line(f"{r['name']}: idle wired / GPU buffers", f"{r['idle_over_buffers_range'][0]:.2f} to {r['idle_over_buffers_range'][1]:.2f}", src13)

    sec("KV precision (Sec. V)")
    q = pd.read_csv(os.path.join(R, "quality_table.csv"))
    for cfgname in ("kv8bit", "kv4bit"):
        sub = q[q.config == cfgname]
        line(f"{cfgname} dNLL range", f"{sub.dnll.min():+.3f} to {sub.dnll.max():+.3f}, max upper bound {sub.hi.max():.3f}, "
             f"passes 0.05 bound: {int(sub.passes_bound.sum())}/{len(sub)}", "results/quality_table.csv")
    mm = pd.read_csv(os.path.join(R, "exp07_mmlu_summary.csv"))
    for b in sorted(mm.bits.unique()):
        sub = mm[mm.bits == b]
        line(f"MMLU {b}-bit KV", "; ".join(f"{r.model} {r.acc16:.3f}->{r.acc:.3f} (p={r.mcnemar_p:.3f})" for r in sub.itertuples()), "results/exp07_mmlu_summary.csv")
    e6 = pd.read_csv(os.path.join(R, "exp06_kv_memory.csv"))
    gg = e6[e6.ctx == 8192].groupby(["model", "bits"]).peak_over_weights_gb.mean().unstack()
    line("peak above weights @8K, 16->8 bit (default chunk)", "; ".join(f"{m} {gg.loc[m,16]:.2f}->{gg.loc[m,8]:.2f}" for m in gg.index), "results/exp06_kv_memory.csv")
    line("ratio of 8-bit to 16-bit peak above weights @8K (default chunk)", "; ".join(f"{m} x{gg.loc[m,8] / gg.loc[m,16]:.2f}" for m in gg.index), "results/exp06_kv_memory.csv")

    ni = pd.read_csv(os.path.join(R, "kv_noninferiority.csv"))
    for (st, b), g in ni.groupby(["setting", "bits"]):
        line(f"MMLU non-inferiority, {b}-bit, {st} (margin -0.02, post hoc)", f"{int(g.noninferior.sum())}/{len(g)} models; lowest one-sided 95% bound "
             f"{g.lo90.min():+.3f}; " + "; ".join(f"{r.model} {r.diff:+.3f} [{r.lo90:+.3f}, {r.hi90:+.3f}]" for r in g.itertuples()),
             "results/kv_noninferiority.csv (analysis/kv_noninferiority.py)")

    wb = pd.read_csv(os.path.join(R, "exp09b_summary.csv"))
    for r in wb.itertuples():
        line(f"rotating window root cause, {r.name}", f"excess over sink control: as shipped {r.stock_excess:+.3f} [{r.stock_lo:+.3f}, {r.stock_hi:+.3f}], "
             f"sink mask fixed {r.fixed_excess:+.3f} [{r.fixed_lo:+.3f}, {r.fixed_hi:+.3f}]; fixed vs full cache {r.fixed_vs_full:+.3f}; "
             f"share removed {100 * r.share_removed:.0f}%" if r.share_removed == r.share_removed else
             f"excess over sink control: as shipped {r.stock_excess:+.3f}, fixed {r.fixed_excess:+.3f}; fixed vs full {r.fixed_vs_full:+.3f}",
             "results/exp09b_summary.csv (analysis/window_rootcause.py; Amendment 16)")
        if hasattr(r, "gap_excess") and r.gap_excess == r.gap_excess:
            line(f"gap control (original positions), {r.name}", f"excess over sink {r.gap_excess:+.3f} [{r.gap_lo:+.3f}, {r.gap_hi:+.3f}]; fixed window minus gap "
                 f"{r.fixed_minus_gap:+.3f} [{r.fixed_minus_gap_lo:+.3f}, {r.fixed_minus_gap_hi:+.3f}]", "results/exp09b_summary.csv (Amendment 17)")
    if os.path.exists(os.path.join(R, "exp09d_summary.json")):
        od = json.load(open(os.path.join(R, "exp09d_summary.json")))
        line("one-token prefill, Llama-3.2-1B", f"windows {od['windows']}: max |one-token - fixed| {od['max_abs_onetoken_minus_fixed']:.4f}; one-token - gap "
             f"{od['mean_onetoken_minus_gap']:+.3f}", "results/exp09d_summary.json (Amendment 17b)")

    sec("Prefill-chunk recipe (Sec. V)")
    e8 = pd.read_csv(os.path.join(R, "exp08_kv8_prefill.csv"))
    a = e8.groupby(["model", "ctx", "bits", "step"])[["peak_over_weights_gb", "steady_kv_gb", "ttft_s"]].mean().reset_index()
    for (m, ctx), sub in a.groupby(["model", "ctx"]):
        p8 = sub[(sub.bits == 8) & (sub.step == 256)]
        p16 = sub[(sub.bits == 16) & (sub.step == 2048)]
        if len(p8) and len(p16):
            line(f"{m} ctx {ctx}: 8-bit chunk 256 vs 16-bit chunk 2048",
                 f"peak {p8.peak_over_weights_gb.iloc[0]:.2f} vs {p16.peak_over_weights_gb.iloc[0]:.2f} GiB "
                 f"({100*(p8.peak_over_weights_gb.iloc[0]/p16.peak_over_weights_gb.iloc[0]-1):+.0f}%), "
                 f"steady KV {p8.steady_kv_gb.iloc[0]:.2f} vs {p16.steady_kv_gb.iloc[0]:.2f}, "
                 f"TTFT {p8.ttft_s.iloc[0]:.2f} vs {p16.ttft_s.iloc[0]:.2f} s ({100*(p8.ttft_s.iloc[0]/p16.ttft_s.iloc[0]-1):+.0f}%)",
                 "results/exp08_kv8_prefill.csv")
    mech = pd.read_csv(os.path.join(R, "kv8_mechanism.csv"))
    ss_res = float(((mech.extra_gb - mech.pred_extra_gb) ** 2).sum()); ss_tot = float(((mech.extra_gb - mech.extra_gb.mean()) ** 2).sum())
    line("mechanism fit", f"R^2 {1-ss_res/ss_tot:.3f} over {len(mech)} points", "results/kv8_mechanism.csv")
    rq = pd.read_csv(os.path.join(R, "recipe_quality_nll.csv"))
    line("recipe quality dNLL @chunk 256", "; ".join(f"{r.model} {r.dnll:+.4f} [{r.lo:+.4f},{r.hi:+.4f}]" for r in rq.itertuples()), "results/recipe_quality_nll.csv")
    mm2 = pd.read_csv(os.path.join(R, "exp07_mmlu_summary_step256.csv"))
    line("recipe MMLU @chunk 256", "; ".join(f"{r.model} {r.diff:+.3f} (p={r.mcnemar_p:.2f})" for r in mm2.itertuples()), "results/exp07_mmlu_summary_step256.csv")

    sec("Predictor (Sec. VI)")
    fp = pd.read_csv(os.path.join(R, "footprint_predictor_eval.csv"))
    for pred in fp.predictor.unique():
        r = fp[(fp.predictor == pred) & (fp.subset == "ALL")].iloc[0]
        line(pred, f"median |err| {r.median_abs:.3f} GiB, p95 {r.p95_abs:.3f}, n={int(r.n)}", "results/footprint_predictor_eval.csv")

    sec("Held-out hardware policies (Sec. VII, Table III)")
    d = pd.read_csv(os.path.join(R, "raw", "exp03_heldout_hw_merged", "cells.csv"))
    for pol in sorted(d.policy.unique()):
        sub = d[d.policy == pol]
        s06 = sub[sub.load == 1.0].slo_attain.mean(); s09 = sub[sub.load == 1.5].slo_attain.mean()
        if pol == "unmanaged":
            line(pol, f"SLO {s06:.3f} @0.6 req/s, {s09:.3f} @0.9", "results/raw/exp03_heldout_hw_merged/cells.csv")
        else:
            r = paired_by_seed(d, pol, "unmanaged", "slo_attain")
            line(pol, f"SLO {s06:.3f} / {s09:.3f}; delta {r['mean_diff']:+.3f} [{r['ci_lo']:+.3f},{r['ci_hi']:+.3f}], "
                      f"below unmanaged in {r['n_neg']}/{r['n_seeds']} seeds", "results/raw/exp03_heldout_hw_merged/cells.csv")
    v = paired_by_seed(d, "load_on_demand", "unmanaged", "v_cold_p99_ms")
    line("synthetic cold-page p99: evict models", f"{d[d.policy=='load_on_demand'].v_cold_p99_ms.mean():.3f} vs "
         f"{d[d.policy=='unmanaged'].v_cold_p99_ms.mean():.3f} ms; delta {v['mean_diff']:+.2f} [{v['ci_lo']:+.2f},{v['ci_hi']:+.2f}], {v['n_neg']}/{v['n_seeds']} seeds", "same")
    v8 = paired_by_seed(d, "fixedkv8", "unmanaged", "v_cold_p99_ms")
    line("synthetic cold-page p99: 8-bit KV", f"{d[d.policy=='fixedkv8'].v_cold_p99_ms.mean():.3f} ms; delta {v8['mean_diff']:+.2f} "
         f"[{v8['ci_lo']:+.2f},{v8['ci_hi']:+.2f}], {v8['n_neg']}/{v8['n_seeds']} seeds, p={v8['p']:.3f}", "same")
    sens = pd.read_csv(os.path.join(R, "sensitivity_slo.csv"))
    line("SLO-definition sensitivity", f"controller delta range {sens.pressure_aware_tuned_diff.min():+.3f} to "
         f"{sens.pressure_aware_tuned_diff.max():+.3f} over {len(sens)} definitions; gate2 win in {int(sens.gate2_win.sum())}", "results/sensitivity_slo.csv")

    sec("Study B (Sec. VII)")
    b = pd.read_csv(os.path.join(R, "raw", "exp03_studyB_heldout", "cells.csv"))
    bn = b[b.policy != "idle"]
    for pol in sorted(bn.policy.unique()):
        sub = bn[bn.policy == pol]
        line(pol, f"SLO {sub.slo_attain.mean():.3f}, app-launch p50 {sub.c_on_p50.mean():.3f} s, p95 {sub.c_on_p95.mean():.3f} s", "results/raw/exp03_studyB_heldout/cells.csv")
    idle = b[b.policy == "idle"]
    line("idle control (no stack)", f"app-launch p50 {idle.c_on_p50.mean():.3f} s, p95 {idle.c_on_p95.mean():.3f} s, n={len(idle)}", "same")
    for metric in ("slo_attain", "c_on_p95"):
        r = paired_by_seed(bn, "ar_tuned", "unmanaged", metric)
        line(f"ar_tuned vs unmanaged ({metric})", f"{r['mean_diff']:+.3f} [{r['ci_lo']:+.3f},{r['ci_hi']:+.3f}], "
             f"neg/pos {r['n_neg']}/{r['n_pos']} of {r['n_seeds']} seeds, p={r['p']:.4f}", "same")

    sec("Simulator validation (Sec. VII)")
    sv = pd.read_csv(os.path.join(R, "sim_validation_all.csv"))
    line("validation", f"{len(sv)} cells, {int(sv.n.sum())} requests; Spearman median {sv.spearman_ttft.median():.3f} "
         f"(min {sv.spearman_ttft.min():.3f}); MdAPE TTFT {sv.mdape_ttft.median():.3f}, e2e {sv.mdape_e2e.median():.3f}; "
         f"p95 ratio {sv.p95_ratio.min():.2f}-{sv.p95_ratio.max():.2f}", "results/sim_validation_all.csv")
    sp = pd.read_csv(os.path.join(R, "sim_heldout_conv_r0.45_pooled.csv"))
    line("simulated crash regime", "; ".join(f"{r.policy} SLO {r.slo:.3f} worst {r.worst:.3f} crash {r.crash:.3f}" for r in sp.itertuples()), "results/sim_heldout_conv_r0.45_pooled.csv")

    amendments_18_19()
    out = os.path.join(R, "PAPER_NUMBERS.md")
    open(out, "w").write("\n".join(L) + "\n")
    print("\n".join(L[:12]))
    print(f"\n... wrote {out} ({len(L)} lines)")


if __name__ == "__main__":
    main()
