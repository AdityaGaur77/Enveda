"""TASK_FORMULA analysis: turn work/formula_bench.json into the numbers the report needs.

Reports, over the 100 held-out timsTOF class-3 truths:
  * formula top-1 / top-3 accuracy of the SIRIUS-style fragment-explanation predictor,
    against two baselines (largest formula group; random);
  * the truth rank distribution in the full tier (baseline: median 622, MRR@25 0.0302)
    vs restricted to the true formula (oracle ceiling), the predicted top-1 and top-3;
  * the 5-slot merge gain = 0.4 * (796/897) * MRR over scorer ranks 1..5 (slot 2r);
  * stratified tables by truth-formula share of the window.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
Q = 796 / 897


def mrr(v, k):
    v = pd.to_numeric(v, errors="coerce")
    return float((1.0 / v.where(v <= k)).fillna(0.0).mean())


def merge5(v):
    v = pd.to_numeric(v, errors="coerce")
    return float(np.mean([1.0 / (2 * int(x)) if pd.notna(x) and 1 <= x <= 5 else 0.0 for x in v]))


def col(df, name, label, k=25):
    v = pd.to_numeric(df[name], errors="coerce")
    n = int(v.notna().sum())
    print(f"| {label} | {n} | {v.median():.0f} | {int((v<=1).sum())} | {int((v<=25).sum())} | "
          f"{int((v<=60).sum())} | {mrr(v,k):.4f} | {merge5(v):.4f} | {0.4*Q*merge5(v):+.4f} |")


def main():
    d = json.loads((W / "formula_bench.json").read_text(encoding="utf-8"))
    df = pd.DataFrame(d["rows"])
    df["truth_share"] = df.n_truth_keys / df.n_keys
    print(f"molecules {len(df)}  wall {d.get('wall')}\n")

    print("## formula predictor")
    for c, lab in (("f_rank_adj", "adj (raw - null)"), ("f_rank_raw", "raw explained")):
        v = pd.to_numeric(df[c], errors="coerce")
        print(f"{lab:20s} top1 {float((v<=1).mean()):.3f}  top3 {float((v<=3).mean()):.3f}  "
              f"top5 {float((v<=5).mean()):.3f}  median {v.median():.0f}")
    big = df.big_group_is_truth if "big_group_is_truth" in df else None
    v = pd.to_numeric(df.f_rank_adj, errors="coerce")
    print(f"largest-group baseline top1 {float((df.f_rank_adj_1).mean()) if 'f_rank_adj_1' in df else 'NA'}")
    print(f"top1 formula hits truth {int((v<=1).sum())}/{len(df)}; top3 {int((v<=3).sum())}/{len(df)}")

    print("\n## truth rank by tier")
    print("| tier | n | median | <=1 | <=25 | <=60 | MRR@25 | merge5 MRR | merge5 gain |")
    print("|---|---|---|---|---|---|---|---|---|")
    col(df, "rank_model_all", "full tier, model")
    col(df, "rank_blend_all", "full tier, blend")
    col(df, "rank_pop_all", "full tier, popularity")
    col(df, "rank_model_truthformula", "truth formula only (oracle), model")
    col(df, "rank_blend_truthformula", "truth formula only (oracle), blend")
    col(df, "rank_model_top1", "predicted top-1 formula, model")
    col(df, "rank_model_top3", "predicted top-3 formulas, model")
    col(df, "rank_blend_top1", "predicted top-1 formula, blend")
    col(df, "rank_blend_top3", "predicted top-3 formulas, blend")

    print("\n## restricted tier sizes")
    for c in ("n_keys", "n_truth_keys", "n_top1", "n_top3", "n_formulas"):
        v = pd.to_numeric(df[c], errors="coerce")
        print(f"{c:14s} p10 {v.quantile(.1):.0f}  p50 {v.median():.0f}  p90 {v.quantile(.9):.0f}")

    print("\n## by truth-formula share")
    bins = [0, .25, .5, .75, 1.01]
    df["share_bin"] = pd.cut(df.truth_share, bins, right=False)
    for b, g in df.groupby("share_bin", observed=True):
        r = pd.to_numeric(g.rank_model_all, errors="coerce")
        ro = pd.to_numeric(g.rank_model_truthformula, errors="coerce")
        r1 = pd.to_numeric(g.rank_model_top1, errors="coerce")
        r3 = pd.to_numeric(g.rank_model_top3, errors="coerce")
        print(f"share {str(b):12s} n={len(g):3d}  full med {r.median():6.0f} MRR25 {mrr(r,25):.3f} | "
              f"oracle med {ro.median():5.0f} MRR25 {mrr(ro,25):.3f} | "
              f"top1 med {r1.median() if r1.notna().any() else float('nan'):7.1f} MRR25 {mrr(r1,25):.3f} | "
              f"top3 med {r3.median() if r3.notna().any() else float('nan'):7.1f} MRR25 {mrr(r3,25):.3f}")

    print("\n## is restriction the binding constraint?")
    v = pd.to_numeric(df.rank_model_top1, errors="coerce")
    oracle = pd.to_numeric(df.rank_model_truthformula, errors="coerce")
    print(f"molecules where predicted top-1 formula != truth: {int(v.isna().sum())}/{len(df)}")
    print(f"molecules truth <=25 in full tier: {int((pd.to_numeric(df.rank_model_all, errors='coerce')<=25).sum())}")
    print(f"molecules truth <=25 in truth formula: {int((oracle<=25).sum())}")
    print(f"truth median rank inside truth formula / full: "
          f"{oracle.median():.0f} / {pd.to_numeric(df.rank_model_all, errors='coerce').median():.0f}")


if __name__ == "__main__":
    main()
