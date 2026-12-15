"""Bootstrap CIs for TASK_FORMULA headline numbers + formula-group baselines."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
Q = 796 / 897
RNG = np.random.default_rng(20261202)


def ci(vals, stat=np.mean, n=4000):
    v = np.asarray(vals, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return (float("nan"),) * 3
    bs = np.array([stat(v[RNG.integers(0, len(v), len(v))]) for _ in range(n)])
    return float(stat(v)), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def mrr_at(v, k):
    v = np.asarray(v, float)
    ok = np.isfinite(v) & (v <= k)
    return float(np.where(ok, 1.0 / v, 0.0).mean())


def merge5(v):
    v = np.asarray(v, float)
    return float(np.mean([1.0 / (2 * int(x)) if np.isfinite(x) and 1 <= x <= 5 else 0.0 for x in v]))


def main():
    b = pd.DataFrame(json.loads((W / "formula_bench.json").read_text(encoding="utf-8"))["rows"])
    g = pd.DataFrame(json.loads((W / "formula_groups.json").read_text(encoding="utf-8"))["rows"])
    g = g.set_index("key").loc[b.key]

    print("== formula predictor (rank of truth formula among window formulas) ==")
    for c in ("f_rank_adj", "f_rank_raw"):
        v = b[c].to_numpy(float)
        for k in (1, 3, 5, 10):
            m, lo, hi = ci((v <= k).astype(float))
            print(f"  {c:10s} top{k:<2d} {m:.3f} [{lo:.3f},{hi:.3f}]")
        m, lo, hi = ci(v, np.median)
        print(f"  {c:10s} median {m:.0f} [{lo:.0f},{hi:.0f}]")

    print("\n== baselines: rank formulas by group size / by total popularity ==")
    # group-size ranking, done directly from formula_groups.json
    gs1, gs3 = [], []
    for k, r in g.iterrows():
        fg = r.formula_groups
        order = sorted(fg, key=lambda f: (-fg[f], f))
        gs1.append(order[0] == r.truth_formula)
        gs3.append(r.truth_formula in order[:3])
    m, lo, hi = ci(np.array(gs1, float))
    print(f"  largest-group top1 {m:.3f} [{lo:.3f},{hi:.3f}]")
    m, lo, hi = ci(np.array(gs3, float))
    print(f"  largest-group top3 {m:.3f} [{lo:.3f},{hi:.3f}]")

    print("\n== tiers: MRR@25, 5-slot merge, gain, paired delta vs full ==")
    cols = ["rank_model_all", "rank_model_truthformula", "rank_model_top1", "rank_model_top3",
            "rank_blend_all", "rank_blend_truthformula", "rank_blend_top3"]
    base = b["rank_model_all"].to_numpy(float)
    for c in cols:
        v = b[c].to_numpy(float)
        m5 = merge5(v)
        d = np.array([merge5([x]) - merge5([y]) if False else 0 for x, y in zip(v, base)])
        # paired per-molecule 5-slot reciprocal ranks
        pv = np.array([1.0 / (2 * int(x)) if np.isfinite(x) and 1 <= x <= 5 else 0.0 for x in v])
        pb = np.array([1.0 / (2 * int(x)) if np.isfinite(x) and 1 <= x <= 5 else 0.0 for x in base])
        mm, mlo, mhi = ci(pv)
        dm, dlo, dhi = ci(pv - pb)
        print(f"  {c:26s} MRR5 {mm:.4f} [{mlo:.4f},{mhi:.4f}]  gain {0.4*Q*m5:+.4f} "
              f" gainCI [{0.4*Q*mlo:+.4f},{0.4*Q*mhi:+.4f}]  delta_gain {0.4*Q*dm:+.4f} [{0.4*Q*dlo:+.4f},{0.4*Q*dhi:+.4f}]")

    print("\n== what a perfect formula predictor buys (oracle restriction) ==")
    for c, lab in (("rank_model_all", "model full"), ("rank_model_truthformula", "model oracle"),
                   ("rank_blend_all", "blend full"), ("rank_blend_truthformula", "blend oracle")):
        v = b[c].to_numpy(float)
        print(f"  {lab:14s} MRR25 {mrr_at(v,25):.4f}  <=25 {int((v<=25).sum())}  <=5 {int((v<=5).sum())}")

    print("\n== how often does a wrong top-1 formula kill a truth that the full tier had at <=25? ==")
    full = b.rank_model_all.to_numpy(float)
    top1 = b.rank_model_top1.to_numpy(float)
    lost = (full <= 25) & ~np.isfinite(top1)
    print(f"  truths at full-tier <=25 that top-1 restriction drops: {int(lost.sum())} / {int((full<=25).sum())}")
    top3 = b.rank_model_top3.to_numpy(float)
    lost3 = (full <= 25) & ~np.isfinite(top3)
    print(f"  truths at full-tier <=25 that top-3 restriction drops: {int(lost3.sum())} / {int((full<=25).sum())}")
    print("\n  where the predictor is right (top1 == truth):")
    ok = np.isfinite(top1)
    print(b.loc[ok, ["key", "n_keys", "n_truth_keys", "f_rank_adj", "rank_model_all",
                     "rank_model_truthformula", "rank_model_top1"]].to_string(index=False))
    print("\n  n_truth_keys when top-1 is right:", int(b.loc[ok, "n_truth_keys"].median()), "median")


if __name__ == "__main__":
    main()
