"""Pooled shielding test over EVERY existing hardware request (no new runs).

Question: once GPU sharing is accounted for, does a request's decode (and prefill) speed depend on memory pressure?
If the stack is shielded, it should not -- across all configurations ever run (ballast 0-7 GiB, contexts 2K-16K,
loads, policies, residency budgets, foreground pulses), not just the single-target sweep.

Per completed 16-bit, full-cache request we compute:
  decode_ratio  = measured decode ms/token / isolated decode ms/token for that model at that context (calibration)
  prefill_ratio = measured prefill time    / isolated prefill time for that model at that prompt length
  concurrency   = time-weighted number of OTHER requests in flight in the same cell during this request's window
  pressure      = from host telemetry inside the window: max OS pressure level, mean swap-out rate, min available RAM
Model: log(ratio) ~ log1p(concurrency) + foreground-load flag + pressure terms, with a CELL-CLUSTERED bootstrap
(requests in one cell are not independent). The cleanest subset is solo decodes (concurrency ~ 0), where any
slowdown cannot come from GPU sharing.
"""
from __future__ import annotations

import glob
import json
import os
import sys

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GIB = 2**30
SKIP = ("smoke", "ballasttest", "gate0", "recipe_kv8", "heldout_hw_merged", "swapbal", "chain", "heldout_hw_b5all", "heldout_hw_pacorr", "exp18", "energy", "exp19")


def isolated_curves():
    cal = json.load(open(os.path.join(ROOT, "results", "calibration.json")))["models"]
    dec, pre = {}, {}
    for m, c in cal.items():
        xs = sorted(int(k) for k in c["dec_ms_at_ctx"])
        ys = [c["dec_ms_at_ctx"][str(x)] for x in xs]
        dec[m] = (np.array(xs, float), np.array(ys, float))
        rows = c["raw"]
        cx = sorted({r["ctx"] for r in rows})
        cy = [float(np.median([r["ttft_s"] for r in rows if r["ctx"] == x])) for x in cx]
        pre[m] = (np.array([0] + cx, float), np.array([0] + cy, float))
    def interp(xs, ys, x):
        if x <= xs[-1]:
            return float(np.interp(x, xs, ys))
        slope = (ys[-1] - ys[-2]) / (xs[-1] - xs[-2])
        return float(ys[-1] + slope * (x - xs[-1]))
    return (lambda m, c: interp(*dec[m], c)), (lambda m, n: interp(*pre[m], n))


def build() -> pd.DataFrame:
    dec_iso, pre_iso = isolated_curves()
    rows = []
    for rp in sorted(glob.glob(os.path.join(ROOT, "results", "raw", "*", "*", "results.json"))):
        cell = os.path.dirname(rp)
        run = os.path.basename(os.path.dirname(cell))
        if any(k in run for k in SKIP):
            continue
        hp, mp = os.path.join(cell, "host.csv"), os.path.join(cell, "meta.json")
        if not (os.path.exists(hp) and os.path.exists(mp)):
            continue
        meta = json.load(open(mp))
        res = json.load(open(rp))
        h = pd.read_csv(hp)
        if len(h) < 2:
            continue
        h = h.sort_values("t")
        dt = h.t.diff().clip(lower=1e-3)
        h["swapout_rate"] = (h.swapouts.diff() / dt).fillna(0).clip(lower=0)
        intervals = [(r["t_start"], r["t_end"]) for r in res if not r["error"] and r.get("t_start") and r.get("t_end")]
        fg = bool(meta.get("victim_gib") or os.path.exists(os.path.join(cell, "pulse.csv")) or os.path.exists(os.path.join(cell, "probe.csv")))
        if intervals:                                    # whole-cell peaks (LIMITATIONS 38): every sample from the first request start to the last request end
            hc = h[(h.t >= min(s for s, _ in intervals) - 0.25) & (h.t <= max(e for _, e in intervals) + 0.25)]
        else:
            hc = h.iloc[0:0]
        cell_wired = float(hc.wired.max() / GIB) if len(hc) else np.nan
        cell_press = int(hc.pressure.max()) if len(hc) else -1
        for r in res:
            tt = r.get("tok_t") or []
            if r["error"] or len(tt) < 3 or (r.get("kv_bits") or 16) != 16 or r.get("max_kv_size"):
                continue
            m = r["model"]
            d0, d1 = tt[0], tt[-1]
            n = len(tt)
            dec_ms = 1e3 * (d1 - d0) / (n - 1)
            dec_ratio = dec_ms / dec_iso(m, r["n_prompt"] + n / 2)
            pre_s = r["t_first"] - r["t_start"] if r.get("t_first") and r.get("t_start") else np.nan
            pre_ratio = pre_s / pre_iso(m, r["n_prompt"]) if pre_s and pre_s > 0 else np.nan
            win = max(1e-6, d1 - d0)
            conc = sum(max(0.0, min(e, d1) - max(s, d0)) for s, e in intervals) / win - 1.0   # minus itself
            w = h[(h.t >= d0 - 0.25) & (h.t <= d1 + 0.25)]
            if len(w) == 0:
                w = h.iloc[[int(np.argmin(np.abs(h.t.to_numpy() - (d0 + d1) / 2)))]]
            rows.append(dict(run=run, cell=os.path.basename(cell), cell_id=f"{run}/{os.path.basename(cell)}", model=m,
                             ballast=meta.get("ballast_gib", 0.0), n_prompt=r["n_prompt"], n_tok=n,
                             dec_ms=dec_ms, dec_ratio=dec_ratio, pre_ratio=pre_ratio, concurrency=max(0.0, conc), fg_load=fg,
                             pressure_max=int(w.pressure.max()), swapout_rate=float(w.swapout_rate.mean()),
                             avail_min_gib=float(w.avail.min() / GIB), wired_max_gib=float(w.wired.max() / GIB),
                             comp_gib=float(w.comp_occupied.max() / GIB),
                             cell_wired_max_gib=cell_wired, cell_pressure_max=cell_press))
    return pd.DataFrame(rows)


def ols(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return beta


def cluster_boot(df, cols, ycol, B=1000, seed=0):
    rng = np.random.default_rng(seed)
    cells = df.cell_id.unique()
    groups = {c: df.index[df.cell_id == c].to_numpy() for c in cells}
    Xf = np.column_stack([np.ones(len(df))] + [df[c].to_numpy(float) for c in cols])
    yf = df[ycol].to_numpy(float)
    est = ols(Xf, yf)
    boots = []
    for _ in range(B):
        idx = np.concatenate([groups[c] for c in rng.choice(cells, size=len(cells), replace=True)])
        sub = df.loc[idx]
        X = np.column_stack([np.ones(len(sub))] + [sub[c].to_numpy(float) for c in cols])
        boots.append(ols(X, sub[ycol].to_numpy(float)))
    boots = np.array(boots)
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    return est, lo, hi


def fe_boot(df, cols, ycol, group="run", B=600, seed=3):
    """OLS with one intercept per experiment family (fixed effects), so pressure is compared only with no pressure
    inside the same family; cell-clustered bootstrap. Returns estimates for `cols` only."""
    rng = np.random.default_rng(seed)
    cells = df.cell_id.unique()
    groups = {c: df.index[df.cell_id == c].to_numpy() for c in cells}
    levels = np.array(sorted(df[group].unique()))

    def fit(sub):
        D = (sub[group].to_numpy()[:, None] == levels[None, :]).astype(float)
        X = np.column_stack([sub[c].to_numpy(float) for c in cols] + [D])
        return ols(X, sub[ycol].to_numpy(float))[:len(cols)]

    est = fit(df)
    boots = np.array([fit(df.loc[np.concatenate([groups[c] for c in rng.choice(cells, size=len(cells), replace=True)])])
                      for _ in range(B)])
    lo, hi = np.percentile(boots, [2.5, 97.5], axis=0)
    return est, lo, hi


def within_family(df, label, cols) -> dict:
    """Pressure effect inside each experiment family (run) that saw both normal and elevated OS pressure."""
    varied = df.groupby("run").press_warn.transform(lambda s: s.nunique() > 1)
    fam = df[varied].reset_index(drop=True)
    est, lo, hi = fe_boot(fam, cols, "log_dec")
    print(f"\nWITHIN-FAMILY fixed effects, {label}: {fam.run.nunique()} families with pressure variation, {len(fam)} requests, "
          f"{fam.cell_id.nunique()} cells")
    for name, e, a, b in zip(cols, est, lo, hi):
        print(f"  {name:12s} {e:+.4f}  [{a:+.4f}, {b:+.4f}]   -> {100*(np.exp(e)-1):+.2f}% [{100*(np.exp(a)-1):+.2f}%, {100*(np.exp(b)-1):+.2f}%]")
    print("  per family (elevated vs normal pressure" + (", controlling for concurrency):" if "log1p_conc" in cols else "):"))
    eff = []
    for run, g in fam.groupby("run"):
        if min((g.press_warn == 1).sum(), (g.press_warn == 0).sum()) < 20:
            continue
        X = np.column_stack([np.ones(len(g))] + [g[c].to_numpy(float) for c in cols if c == "log1p_conc"] + [g.press_warn.to_numpy(float)])
        e = 100 * (np.exp(ols(X, g.log_dec.to_numpy(float))[-1]) - 1)
        eff.append(e)
        print(f"    {run:40s} {e:+.1f}%  (n elevated {int((g.press_warn == 1).sum())}, normal {int((g.press_warn == 0).sum())})")
    if eff:
        print(f"  range over {len(eff)} families: {min(eff):+.1f}% ... {max(eff):+.1f}%")
    pct = lambda v: round(100 * (float(np.exp(v)) - 1), 3)
    return dict(families=int(fam.run.nunique()), requests=int(len(fam)), cells=int(fam.cell_id.nunique()),
                terms={c: dict(pct=pct(e), lo=pct(a), hi=pct(b)) for c, e, a, b in zip(cols, est, lo, hi)},
                per_family_pct=[round(float(x), 3) for x in eff])


def robustness(df) -> dict:
    """Sensitivity of the primary (solo, within-family) warning-pressure estimate to the solo threshold, and
    leave-one-family-out point estimates. Point estimates only (the bootstrap is reported for the primary spec)."""
    cols = ["fg", "press_warn", "press_crit", "swap_k"]

    def warn_pct(d):
        d = d[d.groupby("run").press_warn.transform(lambda s: s.nunique() > 1)].reset_index(drop=True)
        if d.empty or d.run.nunique() < 2:
            return float("nan")
        levels = np.array(sorted(d.run.unique()))
        D = (d.run.to_numpy()[:, None] == levels[None, :]).astype(float)
        X = np.column_stack([d[c].to_numpy(float) for c in cols] + [D])
        return 100 * (float(np.exp(ols(X, d.log_dec.to_numpy(float))[cols.index("press_warn")])) - 1)

    thr = {str(t): round(warn_pct(df[df.concurrency < t]), 3) for t in (0.05, 0.1, 0.25, 0.5)}
    solo = df[df.concurrency < 0.1]
    lofo = {r: round(warn_pct(solo[solo.run != r]), 3) for r in sorted(solo.run.unique())}
    vals = [v for v in lofo.values() if np.isfinite(v)]
    print("\nROBUSTNESS of the solo within-family warning-pressure effect (%):")
    print("  by solo threshold (other requests in flight <):", thr)
    print(f"  leave one family out: {min(vals):+.2f} .. {max(vals):+.2f} over {len(vals)} fits")
    return dict(by_solo_threshold=thr, leave_one_family_out=dict(min=min(vals), max=max(vals), n=len(vals)))


def main() -> None:
    df = build().replace([np.inf, -np.inf], np.nan)
    df = df[(df.dec_ratio > 0) & df.dec_ratio.notna()].reset_index(drop=True)
    df["log_dec"] = np.log(df.dec_ratio)
    df["log1p_conc"] = np.log1p(df.concurrency)
    df["fg"] = df.fg_load.astype(float)
    df["press_warn"] = (df.pressure_max >= 2).astype(float)
    df["press_crit"] = (df.pressure_max >= 4).astype(float)
    df["swap_k"] = df.swapout_rate / 1000.0                    # thousands of pages/s
    df["avail_short"] = np.clip(2.0 - df.avail_min_gib, 0, None)  # GiB below a 2 GiB comfort level
    out = os.path.join(ROOT, "results", "pooled_shielding.csv")
    df.to_csv(out, index=False)
    print(f"requests {len(df)} in {df.cell_id.nunique()} cells from {df.run.nunique()} runs")
    print(f"pressure covered: level>=2 in {100*df.press_warn.mean():.1f}% of requests, level 4 in {100*df.press_crit.mean():.1f}%; "
          f"swap-out up to {df.swapout_rate.max():.0f} pages/s; available RAM down to {df.avail_min_gib.min():.2f} GiB; "
          f"wired up to {df.wired_max_gib.max():.2f} GiB; ballast 0-{df.ballast.max():g} GiB")
    cols = ["log1p_conc", "fg", "press_warn", "press_crit", "swap_k", "avail_short"]
    est, lo, hi = cluster_boot(df, cols, "log_dec", B=600)
    print("\nALL requests: log(decode ratio) ~ terms   [cell-clustered bootstrap 95% CI]")
    for name, e, a, b in zip(["intercept"] + cols, est, lo, hi):
        print(f"  {name:12s} {e:+.4f}  [{a:+.4f}, {b:+.4f}]   -> x{np.exp(e):.3f}")
    solo = df[df.concurrency < 0.1].reset_index(drop=True)
    print(f"\nSOLO decodes (concurrency < 0.1; no GPU sharing): {len(solo)} requests in {solo.cell_id.nunique()} cells")
    if len(solo) > 50 and solo.cell_id.nunique() > 10:
        cols2 = ["fg", "press_warn", "press_crit", "swap_k", "avail_short"]
        est2, lo2, hi2 = cluster_boot(solo, cols2, "log_dec", B=600, seed=1)
        for name, e, a, b in zip(["intercept"] + cols2, est2, lo2, hi2):
            print(f"  {name:12s} {e:+.4f}  [{a:+.4f}, {b:+.4f}]   -> x{np.exp(e):.3f}")
        print("\nSOLO decode ratio by pressure band (median [IQR], n):")
        bands = pd.cut(solo.swapout_rate, [-1, 1, 500, 5000, 1e9], labels=["none", "<500/s", "500-5000/s", ">5000/s"])
        for b_, g in solo.groupby(bands, observed=True):
            print(f"  swap-out {str(b_):11s} {g.dec_ratio.median():.3f} [{g.dec_ratio.quantile(.25):.3f}-{g.dec_ratio.quantile(.75):.3f}]  n={len(g)}")
        for lvl, g in solo.groupby("pressure_max"):
            print(f"  OS pressure level {lvl}: {g.dec_ratio.median():.3f} [{g.dec_ratio.quantile(.25):.3f}-{g.dec_ratio.quantile(.75):.3f}]  n={len(g)}")
    fe_solo = within_family(solo, "SOLO decodes (primary)", ["fg", "press_warn", "press_crit", "swap_k"])
    fe_all = within_family(df, "ALL requests (secondary; must also model concurrency)", ["log1p_conc", "fg", "press_warn", "press_crit", "swap_k"])
    rob = robustness(df)
    pre = df[df.pre_ratio.notna() & (df.pre_ratio > 0)].reset_index(drop=True)
    pre["log_pre"] = np.log(pre.pre_ratio)
    est3, lo3, hi3 = cluster_boot(pre, cols, "log_pre", B=600, seed=2)
    print("\nPREFILL: log(prefill ratio) ~ terms")
    for name, e, a, b in zip(["intercept"] + cols, est3, lo3, hi3):
        print(f"  {name:12s} {e:+.4f}  [{a:+.4f}, {b:+.4f}]   -> x{np.exp(e):.3f}")
    k = cols.index("log1p_conc") + 1
    bands = pd.cut(solo.swapout_rate, [-1, 1, 500, 5000, 1e9], labels=["none", "<500/s", "500-5000/s", ">5000/s"])
    summary = dict(
        requests=int(len(df)), cells=int(df.cell_id.nunique()), runs=int(df.run.nunique()),
        pct_requests_warn=round(100 * df.press_warn.mean(), 2), pct_requests_crit=round(100 * df.press_crit.mean(), 2),
        max_swapout_pages_s=float(df.swapout_rate.max()), min_avail_gib=round(float(df.avail_min_gib.min()), 3),
        max_wired_gib=round(float(df.wired_max_gib.max()), 3),
        one_concurrent_multiplier=dict(est=round(2 ** est[k], 4), lo=round(2 ** lo[k], 4), hi=round(2 ** hi[k], 4)),
        solo_n=int(len(solo)), solo_cells=int(solo.cell_id.nunique()),
        solo_median_by_swapout={str(b_): dict(median=round(float(g.dec_ratio.median()), 4), n=int(len(g)))
                                for b_, g in solo.groupby(bands, observed=True)},
        solo_median_by_os_level={int(l): dict(median=round(float(g.dec_ratio.median()), 4), n=int(len(g)))
                                 for l, g in solo.groupby("pressure_max")},
        within_family_solo=fe_solo, within_family_all=fe_all, robustness=rob,
        prefill_pct_per_1000_swapout=round(100 * (float(np.exp(est3[cols.index("swap_k") + 1])) - 1), 3),
        prefill_pct_warn=dict(pct=round(100 * (float(np.exp(est3[cols.index("press_warn") + 1])) - 1), 3),
                              lo=round(100 * (float(np.exp(lo3[cols.index("press_warn") + 1])) - 1), 3),
                              hi=round(100 * (float(np.exp(hi3[cols.index("press_warn") + 1])) - 1), 3)))
    sp = os.path.join(ROOT, "results", "pooled_shielding_summary.json")
    json.dump(summary, open(sp, "w"), indent=1)
    print("->", out)
    print("->", sp)


if __name__ == "__main__":
    main()
