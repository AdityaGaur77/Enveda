"""TASK_FORMULA analysis: formula-prediction accuracy, restricted-tier ranks, 5-slot-merge MRR.

Reads work/formula_bench.json (formula_bench.py) and work/formula_groups.json, prints the tables
used in formula.md, with bootstrap CIs over molecules.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
Q = 0.4 * (796 / 897)  # class-3 stratum x hidden share (big_depth)
RNG = np.random.default_rng(20261202)


def boot_ci(vals, fn, n=2000):
    vals = np.asarray(vals, float)
    vals = vals[np.isfinite(vals)]
    if len(vals) == 0:
        return (0.0, 0.0, 0.0)
    bs = [fn(vals[RNG.integers(0, len(vals), len(vals))]) for _ in range(n)]
    return (float(fn(vals)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))


def rate_le(ranks, k):
    r = pd.to_numeric(pd.Series(ranks), errors="coerce")
    return float((r <= k).mean())


def mrr_le(ranks, k):
    r = pd.to_numeric(pd.Series(ranks), errors="coerce")
    return float((1 / r.where(r <= k)).fillna(0).mean())


def merge5(ranks):
    """PubChem candidate at tier rank r<=5 -> output rank 2r (big_depth_top5 arithmetic)."""
    r = pd.to_numeric(pd.Series(ranks), errors="coerce")
    return float(np.mean([1.0 / (2 * int(x)) if pd.notna(x) and x <= 5 else 0.0 for x in r]))


def main():
    d = json.loads((W / "formula_bench.json").read_text())
    rows = pd.DataFrame(d["rows"])
    rows = rows[rows.get("error").isna()] if "error" in rows else rows
    n = len(rows)
    print("n molecules", n)

    # ---------- formula prediction accuracy ----------
    print("\n== formula prediction accuracy (truth formula rank among window formulas) ==")
    for tag in ("adj", "raw"):
        fr = pd.to_numeric(rows[f"f_rank_{tag}"], errors="coerce")
        t1 = (fr == 1)
        t3 = (fr <= 3)
        p1, a1, b1 = boot_ci(t1.astype(float), np.mean)
        p3, a3, b3 = boot_ci(t3.astype(float), np.mean)
        print(f"  {tag:4s} top1 {t1.mean():.3f} [{a1:.3f},{b1:.3f}]  top3 {t3.mean():.3f} [{a3:.3f},{b3:.3f}]  median rank {fr.median():.1f}")
    # priors: biggest formula group, max popularity
    # (recompute from saved fields: n_truth_keys vs n_keys and formula_scores is absent in v2;
    #  fall back to the groups artifact)
    gr = json.loads((W / "formula_groups.json").read_text())["rows"]
    g = pd.DataFrame(gr)

    # ---------- oracle / restricted ranks ----------
    print("\n== truth rank: unrestricted vs formula-restricted ==")
    tab = []
    for col, label in [("rank_model_all", "unrestricted (model)"),
                       ("rank_oracle_model", "truth formula only (oracle, model)"),
                       ("rank_top1_model", "predicted top-1 formula (model)"),
                       ("rank_top3_model", "predicted top-3 formulas (model)"),
                       ("rank_blend_all", "unrestricted (blend)"),
                       ("rank_oracle_blend", "truth formula only (oracle, blend)"),
                       ("rank_top1_blend", "predicted top-1 formula (blend)"),
                       ("rank_top3_blend", "predicted top-3 formulas (blend)")]:
        r = pd.to_numeric(rows[col], errors="coerce")
        tab.append(dict(metric=label, n=int(r.notna().sum()), median=float(r.median()) if r.notna().any() else None,
                        top5=rate_le(r, 5), top25=rate_le(r, 25), top60=rate_le(r, 60),
                        mrr25=mrr_le(r, 25), mrr60=mrr_le(r, 60)))
    print(pd.DataFrame(tab).to_string(index=False, float_format=lambda x: f"{x:.4f}"))

    print("\n== 5-slot merge (tier rank r<=5 -> output rank 2r), gain = 0.4*q*MRR ==")
    for col in ["rank_model_all", "rank_oracle_model", "rank_top1_model", "rank_top3_model",
                "rank_blend_all", "rank_oracle_blend", "rank_top1_blend", "rank_top3_blend"]:
        r = pd.to_numeric(rows[col], errors="coerce")
        m5 = merge5(r)
        p, a, b = boot_ci([1.0 / (2 * int(x)) if pd.notna(x) and x <= 5 else 0.0 for x in r], np.mean, 1000)
        print(f"  {col:22s} MRR5 {m5:.5f}  gain5 {Q*m5:+.5f} [{Q*a:+.5f},{Q*b:+.5f}]  full25 gain {Q*mrr_le(r,25):+.5f}")

    # ---------- shrink factor ----------
    print("\n== restriction size ==")
    rows["shrink"] = rows["n_truth_keys"] / rows["n_keys"]
    rows["shrink_top1"] = rows["n_top1"] / rows["n_keys"]
    rows["shrink_top3"] = rows["n_top3"] / rows["n_keys"]
    print(rows[["n_keys", "n_truth_keys", "shrink", "shrink_top1", "shrink_top3"]]
          .quantile([0.1, 0.25, 0.5, 0.75, 0.9]).round(3).to_string())
    print("windows where the truth formula is the largest group:", float(g.top1_is_truth.mean()))

    # ---------- oracle ceiling in molecules ----------
    ro = pd.to_numeric(rows["rank_oracle_model"], errors="coerce")
    print("\nmolecules whose truth is in top-25 under the oracle formula:", int((ro <= 25).sum()), "/", int(ro.notna().sum()))
    print("molecules whose truth is in top-5 under the oracle formula:", int((ro <= 5).sum()))
    rt = pd.to_numeric(rows["rank_top3_model"], errors="coerce")
    print("molecules whose truth is in top-25 under predicted top-3:", int((rt <= 25).sum()))

    # save a compact table for the report
    rows.to_parquet(W / "formula_bench_rows.parquet", index=False)


if __name__ == "__main__":
    main()
