"""Decompose the oracle formula gain: which windows does a perfect formula actually help, and is
that the same population where (a) the size prior fails and (b) the MS/MS predictor is right?"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
Q = 0.4 * (796 / 897)
b = pd.DataFrame(json.loads((W / "formula_bench.json").read_text(encoding="utf-8"))["rows"])
g = pd.DataFrame(json.loads((W / "formula_groups.json").read_text(encoding="utf-8"))["rows"]).set_index("key").loc[b.key]
b["share"] = b.n_truth_keys / b.n_keys
b["big_is_truth"] = g.top1_is_truth.to_numpy(bool)


def rr(v):
    return np.array([1.0 / (2 * int(x)) if np.isfinite(x) and 1 <= x <= 5 else 0.0 for x in np.asarray(v, float)])


full = rr(b.rank_model_all)
orc = rr(b.rank_model_truthformula)

print("windows with oracle 5-slot credit (truth formula rank <=5 under model):")
m = b.rank_model_truthformula <= 5
print(b.loc[m, ["key", "n_keys", "n_truth_keys", "share", "big_is_truth", "f_rank_adj",
                "rank_model_all", "rank_model_truthformula"]].to_string(index=False))
print("  of these, truth formula is the largest group:", int(b.loc[m, "big_is_truth"].sum()), "/", int(m.sum()))
print("  of these, MS/MS predictor top-1 correct:", int((b.loc[m, "f_rank_adj"] == 1).sum()), "/", int(m.sum()))
print("  total oracle 5-slot RR:", round(orc.sum(), 3), "= gain", round(Q * orc.mean(), 4))

print("\nby truth-formula share:")
bins = [0, .25, .5, .75, 1.01]
b["bin"] = pd.cut(b.share, bins, right=False)
for name, gg in b.groupby("bin", observed=True):
    f = rr(gg.rank_model_all)
    o = rr(gg.rank_model_truthformula)
    t3 = rr(gg.rank_model_top3)
    print(f"  {str(name):12s} n={len(gg):2d}  full {Q*f.mean():+.4f}  oracle {Q*o.mean():+.4f}  "
          f"top3 {Q*t3.mean():+.4f}  MS/MS top1 {float((gg.f_rank_adj==1).mean()):.2f}  "
          f"biggest-group-is-truth {float(gg.big_is_truth.mean()):.2f}")

print("\nwhere the MS/MS predictor is right vs the truth group size and share:")
ok = b.f_rank_adj == 1
print(b.loc[ok, ["key", "n_keys", "n_truth_keys", "share", "big_is_truth", "rank_model_truthformula"]].to_string(index=False))
print("\ncorrect top-1 by share bin:")
print(b.groupby("bin", observed=True).apply(lambda x: float((x.f_rank_adj == 1).mean()), include_groups=False).to_string())
