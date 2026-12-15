"""Lock every number that goes into formula.md."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
Q = 0.4 * (796 / 897)
b = pd.DataFrame(json.loads((W / "formula_bench.json").read_text(encoding="utf-8"))["rows"])
g = pd.DataFrame(json.loads((W / "formula_groups.json").read_text(encoding="utf-8"))["rows"]).set_index("key").loc[b.key]
b["share"] = b.n_truth_keys / b.n_keys
b["big_is_truth"] = g.top1_is_truth.to_numpy()
fr = pd.to_numeric(b.f_rank_adj, errors="coerce")


def rr(v):
    return np.array([1.0 / (2 * int(x)) if np.isfinite(x) and 1 <= x <= 5 else 0.0 for x in np.asarray(v, float)])


print("A. truth formula present in every window:",
      all(b.truth_formula.isin(b.formula_scores.apply(lambda d: set(d)))) )
print("   min truth-formula keys:", int(b.n_truth_keys.min()))

print("\nB. predictor")
print("   adj  top1 %d/100  top3 %d/100  top5 %d/100  median %.0f" %
      ((fr == 1).sum(), (fr <= 3).sum(), (fr <= 5).sum(), fr.median()))
print("   raw  top1 %d/100  top3 %d/100  median %.0f" %
      ((b.f_rank_raw == 1).sum(), (b.f_rank_raw <= 3).sum(), b.f_rank_raw.median()))
print("   usable-spectrum subset (n=91): top1 %d top3 %d" %
      (((fr == 1) & b.formula_scores.apply(lambda d: any(float(v) > -0.5 for v in d.values()))).sum(),
       ((fr <= 3) & b.formula_scores.apply(lambda d: any(float(v) > -0.5 for v in d.values()))).sum()))

print("\nC. restricted tiers")
for name, col in (("full, model", "rank_model_all"), ("oracle formula, model", "rank_model_truthformula"),
                  ("top1 formula, model", "rank_model_top1"), ("top3 formulas, model", "rank_model_top3"),
                  ("full, blend", "rank_blend_all"), ("oracle formula, blend", "rank_blend_truthformula"),
                  ("top3 formulas, blend", "rank_blend_top3")):
    v = pd.to_numeric(b[col], errors="coerce")
    r5 = rr(v).mean()
    print(f"   {name:24s} kept {int(v.notna().sum()):3d}  median {v.median():7.0f}  "
          f"<=25 {int((v<=25).sum()):3d}  MRR5 {r5:.4f}  gain {Q*r5:+.4f}")

print("\nD. split by truth-formula share<25%")
lo = b.share < 0.25
for name, col in (("full", "rank_model_all"), ("oracle", "rank_model_truthformula"),
                  ("top1", "rank_model_top1"), ("top3", "rank_model_top3")):
    v = pd.to_numeric(b.loc[lo, col], errors="coerce")
    print(f"   {name:7s} n={len(v)} kept {int(v.notna().sum())} gain {Q*rr(v).mean():+.4f}")

print("\nE. predictor's 5 wins")
ok = fr == 1
print("   all are windows where the biggest formula group is the truth:", bool(b.loc[ok, "big_is_truth"].all()))
print("   their tier ranks inside the truth formula:", [int(x) for x in b.loc[ok, "rank_model_truthformula"]])
print("   their shares:", [round(x, 3) for x in b.loc[ok, "share"]])
print("   the 7 windows with any oracle slot credit have share:",
      [round(x, 3) for x in b.loc[b.rank_model_truthformula <= 5, "share"]])

print("\nF. score saturation")
allsc = np.array([float(x) for r in b.formula_scores for x in r.values() if float(x) > -0.5])
print(f"   candidate formula scores: n={len(allsc)} p50 {np.median(allsc):.3f} >0.7 {float((allsc>0.7).mean()):.3f}")
best = [max([float(v) for v in r.values() if float(v) > -0.5], default=np.nan) for r in b.formula_scores]
print("   best score per window p50:", round(float(np.nanmedian(best)), 3))

print("\nG. the bar")
print(f"   oracle model gain {Q*rr(b.rank_model_truthformula).mean():+.4f}; blend {Q*rr(b.rank_blend_truthformula).mean():+.4f}")
print(f"   +0.015 needs merge5 MRR {0.015/Q:.4f}; oracle is {rr(b.rank_model_truthformula).mean():.4f}")
