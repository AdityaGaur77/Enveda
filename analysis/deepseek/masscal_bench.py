"""MASSCAL ranking test on the leak-free hard bench.

Primary population: the 590 timsTOF sanpier-validation molecules. No GLACIER/ICEBERG score is read.
The base is the bench's strong leak-free neural/control + popularity order. The pre-registered Gaussian
weight makes |ll(8 ppm)| equal to the shipped mass penalty's 0.15 maximum; multipliers are sensitivity
analyses, not selected deployments. Paired molecule bootstrap compares every arm with the same base.
"""
from __future__ import annotations

import sys
sys.dont_write_bytecode = True
import json
import math
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
OUT = ROOT / "analysis/deepseek/work/masscal"
NBOOT = 10000


def z(v):
    v = np.asarray(v, dtype=np.float64)
    sd = np.nanstd(v)
    return (v - np.nanmean(v)) / sd if sd > 1e-12 else np.zeros_like(v)


def corrected(raw_ppm, centre_ppm):
    raw = np.asarray(raw_ppm, dtype=np.float64)
    return ((1.0 + raw * 1e-6) / (1.0 + float(centre_ppm) * 1e-6) - 1.0) * 1e6


def rr8_order(g, base):
    """The existing hard-bench rr8_fused_ens order (no mass term)."""
    order = np.argsort(-base, kind="stable")
    form = g.formula.to_numpy()
    leader_formula = form[order[0]]
    grp = np.asarray([i for i in order if form[i] == leader_formula], dtype=int)
    new = list(order)
    if len(grp) >= 2:
        pos = np.empty(len(order), dtype=int)
        pos[order] = np.arange(len(order))
        slots = sorted(pos[i] for i in grp)
        fused = z([-math.log(pos[i] + 1) for i in grp]) + z(g.rr8.to_numpy()[grp])
        reo = [grp[j] for j in np.argsort(-fused, kind="stable")]
        for slot, i in zip(slots, reo):
            new[slot] = i
    return np.asarray(new, dtype=int)


def ranks_from_scores(scores):
    # Stable descending sort, 1-based; scores is n_mol x n_cand ragged list.
    return [np.argsort(-s, kind="stable") for s in scores]


def rr25(m, order):
    t = int(m["truth"])
    if t not in order:
        return 0.0
    p = int(np.where(order == t)[0][0])
    return 1.0 / (p + 1) if p < 25 else 0.0


def evaluate(rows, orders):
    rr = np.asarray([rr25(m, o) for m, o in zip(rows, orders)], dtype=np.float64)
    top1 = np.asarray([bool(len(o)) and o[0] == m["truth"] for m, o in zip(rows, orders)], dtype=bool)
    return rr, top1


def main():
    cal = json.loads((OUT / "train_summary.json").read_text(encoding="utf-8"))
    centre = float(cal["calibration"]["global_centre_ppm"])
    sigma = float(cal["calibration"]["gaussian_sigma_robust_ppm"])
    sigma_raw = float(cal["distributions"]["fit_truth_raw"]["mad_sigma"])
    w0 = float(cal["calibration"]["gaussian_weight_matching_shipped_penalty_at_8ppm"])
    w0_raw = float(0.15 / (0.5 * (8.0 / sigma_raw) ** 2))
    C = pd.read_parquet(ROOT / "work/hardbench/bench_hard.parquet")
    cap = pd.read_parquet(ROOT / "work/hardbench/baseline_ranks.parquet",
                          columns=["mid", "truth_in_cap"]).set_index("mid").truth_in_cap
    # Strict bench exclusion: none of the 2,932 bench truths may contribute even to the two scalar fits.
    bench_keys = set(pd.read_parquet(ROOT / "work/hardbench/bench_hard_mols.parquet",
                                    columns=["key"]).key.astype(str))
    TM = pd.read_parquet(OUT / "train_molecules.parquet", columns=["key", "split", "raw_ppm"])
    fit = TM[(TM.split == "fit") & ~TM.key.astype(str).isin(bench_keys)]
    assert len(fit) > 100000 and not fit.key.astype(str).isin(bench_keys).any()
    centre = float(fit.raw_ppm.median())
    fit_corr = corrected(fit.raw_ppm.to_numpy(), centre)
    sigma = float(1.4826 * np.median(np.abs(fit_corr - np.median(fit_corr))))
    fit_raw = fit.raw_ppm.to_numpy()
    sigma_raw = float(1.4826 * np.median(np.abs(fit_raw - np.median(fit_raw))))
    w0 = float(0.15 / (0.5 * (8.0 / sigma) ** 2))
    w0_raw = float(0.15 / (0.5 * (8.0 / sigma_raw) ** 2))
    excluded_fit_rows = int(((TM.split == "fit") & TM.key.astype(str).isin(bench_keys)).sum())

    mols = []
    for mid, g in C.groupby("mid", sort=False):
        y = g.is_truth.to_numpy().astype(bool)
        if y.sum() != 1:
            continue
        nn = g.nn.to_numpy(dtype=np.float64)
        ctrl = g.nn_ctrl.to_numpy(dtype=np.float64)
        ens = 0.5 * z(nn) + 0.5 * z(ctrl)
        base = z(ens) + 0.5 * z(g["pop"].to_numpy(dtype=np.float64))
        raw = g.mass_ppm.to_numpy(dtype=np.float64)
        corr = corrected(raw, centre)
        # rr8 is used only as a secondary, stronger reference order; it is not GLACIER/ICEBERG.
        strong = rr8_order(g, base)
        strong_score = np.empty(len(g), dtype=np.float64)
        strong_score[strong] = -np.arange(len(g), dtype=np.float64)
        mols.append(dict(mid=str(mid), stratum=str(g.stratum.iloc[0]), truth=int(np.argmax(y)),
                         in_cap=bool(cap.get(mid, False)), base=base, raw=raw, corr=corr,
                         strong_score=strong_score))
    print(f"molecules {len(mols)}; centre {centre:+.6f} ppm; sigma {sigma:.6f}; w0 {w0:.8g}", flush=True)

    # Arms are computed once per molecule so paired bootstrap is exact.
    arm_names = ["base", "shipped_piecewise", "gaussian_raw_w0", "gaussian_corrected_w0",
                 "gaussian_corrected_0.5w0", "gaussian_corrected_2w0", "gaussian_corrected_4w0",
                 "gaussian_corrected_z0.05", "gaussian_corrected_z0.10", "strong_rr8",
                 "strong_rr8+shipped_piecewise", "strong_rr8+gaussian_raw_w0",
                 "strong_rr8+gaussian_corrected_w0", "strong_rr8+gaussian_corrected_4w0",
                 "strong_rr8+gaussian_z0.05"]
    for m in mols:
        raw, corr, base = m["raw"], m["corr"], m["base"]
        d = np.abs(raw - (-1.5))
        piece = -0.15 * np.minimum(1.0, np.maximum(0.0, (d - 3.0) / (8.0 - 3.0)))
        ll_raw = -0.5 * (raw / sigma_raw) ** 2
        ll = -0.5 * (corr / sigma) ** 2
        ss = m["strong_score"]
        m["scores"] = {
            "base": base,
            "shipped_piecewise": base + piece,
            "gaussian_raw_w0": base + w0_raw * ll_raw,
            "gaussian_corrected_w0": base + w0 * ll,
            "gaussian_corrected_0.5w0": base + 0.5 * w0 * ll,
            "gaussian_corrected_2w0": base + 2.0 * w0 * ll,
            "gaussian_corrected_4w0": base + 4.0 * w0 * ll,
            "gaussian_corrected_z0.05": base + 0.05 * z(ll),
            "gaussian_corrected_z0.10": base + 0.10 * z(ll),
            "strong_rr8": ss,
            "strong_rr8+shipped_piecewise": z(ss) + piece,
            "strong_rr8+gaussian_raw_w0": z(ss) + w0_raw * ll_raw,
            "strong_rr8+gaussian_corrected_w0": z(ss) + w0 * ll,
            "strong_rr8+gaussian_corrected_4w0": z(ss) + 4.0 * w0 * ll,
            "strong_rr8+gaussian_z0.05": z(ss) + 0.05 * z(ll),
        }
        m["orders"] = {name: np.argsort(-score, kind="stable") for name, score in m["scores"].items()}

    result = dict(protocol=dict(
        bench="work/hardbench; sanpier validation and not sanpier train; no GLACIER/ICEBERG/NIST",
        primary="tims; all molecules; secondary=tims_in_cap and np",
        centre_ppm=centre, sigma_corrected_ppm=sigma, sigma_raw_ppm=sigma_raw,
        fit_molecules_after_bench_exclusion=int(len(fit)), bench_truths_excluded_from_fit=excluded_fit_rows,
        gaussian_w0=w0, gaussian_raw_w0=w0_raw,
        base="z(0.5*z(nn)+0.5*z(nn_ctrl))+0.5*z(pop)",
        w0_definition="0.15/(0.5*(8/sigma)^2), so Gaussian log-likelihood at 8 ppm is -0.15",
        bootstrap="10,000 paired molecule draws, seed 20261203"), arms={})
    rng = np.random.default_rng(20261203)
    for pop, selector in (("tims", lambda m: m["stratum"] == "tims"),
                          ("tims_in_cap", lambda m: m["stratum"] == "tims" and m["in_cap"]),
                          ("np", lambda m: m["stratum"] == "np")):
        rows = [m for m in mols if selector(m)]
        n = len(rows)
        draws = rng.integers(0, n, size=(NBOOT, n))
        vals = {}
        base_rr = None
        base_top = None
        for name in arm_names:
            rr, top = evaluate(rows, [m["orders"][name] for m in rows])
            vals[name] = (rr, top)
            if name == "base":
                base_rr, base_top = rr, top
        pop_out = {}
        print(f"\n{pop}: n={n}", flush=True)
        for name in arm_names:
            rr, top = vals[name]
            # strong_rr8 is a separate baseline; all deltas intentionally remain vs 'base'.
            delta = rr - base_rr
            bd = delta[draws].mean(axis=1)
            lo, hi = np.percentile(bd, [2.5, 97.5])
            base_order = [m["orders"]["base"] for m in rows]
            this_order = [m["orders"][name] for m in rows]
            fix = sum(1 for m, a, b in zip(rows, this_order, base_order)
                      if len(a) and a[0] == m["truth"] and (not len(b) or b[0] != m["truth"]))
            brk = sum(1 for m, a, b in zip(rows, this_order, base_order)
                      if (not len(a) or a[0] != m["truth"]) and len(b) and b[0] == m["truth"])
            rec = dict(n=n, mrr=float(rr.mean()), dmrr=float(delta.mean()),
                       ci95=[float(lo), float(hi)], top1=float(top.mean()),
                       dtop1=float((top.astype(int)-base_top.astype(int)).mean()),
                       rank1_fixed=int(fix), rank1_broken=int(brk),
                       improved=int((rr > base_rr).sum()), worsened=int((rr < base_rr).sum()))
            pop_out[name] = rec
            print(f"  {name:30s} MRR {rr.mean():.6f} d {delta.mean():+.6f} [{lo:+.6f},{hi:+.6f}] "
                  f"top1 {top.mean():.4f} +{fix}/-{brk} improved/worse {rec['improved']}/{rec['worsened']}", flush=True)
        print("  replacement comparisons (Gaussian vs the appropriate existing mass/base rail):", flush=True)
        refs = {
            "gaussian_corrected_w0": "shipped_piecewise",
            "gaussian_corrected_4w0": "shipped_piecewise",
            "strong_rr8+gaussian_corrected_w0": "strong_rr8+shipped_piecewise",
            "strong_rr8+gaussian_corrected_4w0": "strong_rr8+shipped_piecewise",
            "strong_rr8+gaussian_z0.05": "strong_rr8",
        }
        for name, ref in refs.items():
            rr = vals[name][0]
            delta = rr - vals[ref][0]
            bd = delta[draws].mean(axis=1)
            lo, hi = np.percentile(bd, [2.5, 97.5])
            ro = [m["orders"][ref] for m in rows]
            ao = [m["orders"][name] for m in rows]
            fix = sum(1 for m, a, b in zip(rows, ao, ro) if a[0] == m["truth"] and b[0] != m["truth"])
            brk = sum(1 for m, a, b in zip(rows, ao, ro) if a[0] != m["truth"] and b[0] == m["truth"])
            pop_out[name]["replacement"] = dict(reference=ref, dmrr=float(delta.mean()),
                                                ci95=[float(lo), float(hi)], rank1_fixed=int(fix),
                                                rank1_broken=int(brk), improved=int((rr > vals[ref][0]).sum()),
                                                worsened=int((rr < vals[ref][0]).sum()))
            print(f"    {name:36s} - {ref:29s} d {delta.mean():+.6f} [{lo:+.6f},{hi:+.6f}] "
                  f"+{fix}/-{brk}", flush=True)
        result["arms"][pop] = pop_out
    (OUT / "bench_summary.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT/'bench_summary.json'}", flush=True)


if __name__ == "__main__":
    main()
