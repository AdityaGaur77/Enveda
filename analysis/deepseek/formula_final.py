"""Final cuts: size-prior restriction bound, per-molecule wins/losses, and the sub-bar test."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
Q = 0.4 * (796 / 897)
b = pd.DataFrame(json.loads((W / "formula_bench.json").read_text(encoding="utf-8"))["rows"])
g = pd.DataFrame(json.loads((W / "formula_groups.json").read_text(encoding="utf-8"))["rows"]).set_index("key").loc[b.key]


def rr(v):
    return np.array([1.0 / (2 * int(x)) if np.isfinite(x) and 1 <= x <= 5 else 0.0 for x in np.asarray(v, float)])


full = rr(b.rank_model_all)
orc = rr(b.rank_model_truthformula)
t3 = rr(b.rank_model_top3)
t1 = rr(b.rank_model_top1)
big = g.top1_is_truth.to_numpy(bool)
print("A. 5-slot gain, model scoring")
for name, v in (("full tier", full), ("truth formula (oracle)", orc),
                ("predicted top-1", t1), ("predicted top-3", t3),
                ("largest-group prior (restrict to biggest formula)", np.where(big, orc, 0.0))):
    print(f"  {name:52s} MRR5 {v.mean():.4f}  gain {Q*v.mean():+.4f}")

print("\nB. per-molecule effect vs full tier (5-slot RR)")
for name, v in (("oracle", orc), ("top1", t1), ("top3", t3)):
    d = v - full
    print(f"  {name:8s} win {int((d>1e-12).sum())}  loss {int((d<-1e-12).sum())}  "
          f"sum {d.sum():+.3f}  gain delta {Q*d.mean():+.4f}")

print("\nC. bar test")
for name, v in (("oracle model", orc), ("oracle blend", rr(b.rank_blend_truthformula)),
                ("top3 model", t3)):
    gv = Q * v.mean()
    print(f"  {name:14s} gain {gv:+.4f}  clears +0.008? {gv >= 0.008}  clears +0.015? {gv >= 0.015}")

print("\nD. what the truth formula group looks like")
print("  truth-formula keys p10/p50/p90:", [int(x) for x in b.n_truth_keys.quantile([.1, .5, .9])])
print("  windows where truth formula alone > 1,000 keys:", int((b.n_truth_keys > 1000).sum()), "/", len(b))
print("  windows where truth formula alone > 25 keys:", int((b.n_truth_keys > 25).sum()), "/", len(b))
print("  truth rank inside truth formula: <=5", int((b.rank_model_truthformula <= 5).sum()),
      "<=25", int((b.rank_model_truthformula <= 25).sum()),
      "median", float(b.rank_model_truthformula.median()))

print("\nE. predictor failure mode")
print("  windows where the biggest formula group is the truth:", int(big.sum()))
print("  ... and the MS/MS predictor also puts it top-1:", int((big & (b.f_rank_adj == 1)).sum()))
print("  windows where MS/MS top-1 is the truth:", int((b.f_rank_adj == 1).sum()))
print("  windows with a usable monomer spectrum:",
      int(sum(any(float(v) > -0.5 for v in r.values()) for r in b.formula_scores)), "/", len(b))

print("\nF. what would +0.015 need from a restricted tier")
need_mrr5 = 0.015 / Q
print(f"  merge5 MRR >= {need_mrr5:.4f}; oracle is {orc.mean():.4f} (model) / {rr(b.rank_blend_truthformula).mean():.4f} (blend)")
print(f"  i.e. {need_mrr5/orc.mean():.2f}x the perfect-formula ceiling")
