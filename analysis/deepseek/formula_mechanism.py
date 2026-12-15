"""Mechanism checks: is the explanation score biased toward small formulas, and is it saturated?"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
b = pd.DataFrame(json.loads((W / "formula_bench.json").read_text(encoding="utf-8"))["rows"])
g = pd.DataFrame(json.loads((W / "formula_groups.json").read_text(encoding="utf-8"))["rows"]).set_index("key").loc[b.key]

fr = pd.to_numeric(b.f_rank_adj, errors="coerce")
print("truth formula group size (keys), by predictor outcome:")
print("  top1 correct :", b.loc[fr == 1, "n_truth_keys"].describe()[["count", "50%"]].to_dict())
print("  top3 correct :", b.loc[fr <= 3, "n_truth_keys"].median())
print("  top3 wrong   :", b.loc[fr > 3, "n_truth_keys"].median())
print("  spearman(f_rank_adj, n_truth_keys) =", spearmanr(fr, b.n_truth_keys))

# within-window correlation between a formula's score and its group size
rows = []
for r in b.itertuples(index=False):
    fg = g.loc[r.key].formula_groups
    xs, ys = [], []
    for f, sc in r.formula_scores.items():
        if sc > -0.5 and f in fg:
            xs.append(sc)
            ys.append(fg[f])
    if len(xs) >= 5 and len(set(ys)) > 1:
        rho = spearmanr(xs, ys).statistic
        if np.isfinite(rho):
            rows.append(rho)
rows = np.array(rows)
print(f"\nwithin-window spearman(formula score, group size): n={len(rows)} "
      f"mean {rows.mean():+.3f} median {np.median(rows):+.3f} "
      f"share negative {float((rows<0).mean()):.2f}")

# how large is the truth formula group relative to the predicted top-1 group
print("\ntruth group size vs predicted-top1 group size:")
print(pd.DataFrame({"truth_keys": b.n_truth_keys, "top1_keys": b.n_top1}).describe().to_string())

# rank of truth formula by group size vs by MS/MS score
print("\nscore = raw - null; null grows with formula size -> small formulas win")
print("fraction of formula scores > 0.7:", end=" ")
allsc = np.array([x for r in b.itertuples(index=False) for x in r.formula_scores.values() if x > -0.5])
print(float((allsc > 0.7).mean()))
