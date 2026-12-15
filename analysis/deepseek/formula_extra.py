"""Extra TASK_FORMULA cuts: predictors with no usable spectrum, conditional accuracy, best-case bounds."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
df = pd.DataFrame(json.loads((W / "formula_bench.json").read_text(encoding="utf-8"))["rows"])
Q = 796 / 897


def usable(row):
    return any(v > -0.5 for v in row["formula_scores"].values())


df["usable"] = df.apply(usable, axis=1)
print("molecules with >=1 usable monomer spectrum:", int(df.usable.sum()), "/", len(df))
for flag, g in df.groupby("usable"):
    f = pd.to_numeric(g.f_rank_adj, errors="coerce")
    print(f"usable={flag}: n={len(g)} formula top1={(f<=1).mean():.3f} top3={(f<=3).mean():.3f}")

print("\nformula rank deciles (adj):", pd.to_numeric(df.f_rank_adj).quantile([.1, .25, .5, .75, .9]).to_dict())

# among the 18 molecules truth-in-top-25 under oracle, where do they land under the top-3 predictor?
o = pd.to_numeric(df.rank_model_truthformula, errors="coerce")
t3 = pd.to_numeric(df.rank_model_top3, errors="coerce")
in_oracle25 = o <= 25
print("\ntruth <=25 under oracle:", int(in_oracle25.sum()))
print("  of those, truth formula in predicted top-3:", int((in_oracle25 & t3.notna()).sum()))
print("  of those, truth <=25 under predicted top-3:", int((in_oracle25 & (t3 <= 25)).sum()))
print("  of those, truth <=5 under predicted top-3:", int((in_oracle25 & (t3 <= 5)).sum()))

# best-case upper bound for a size-ranked (largest-group) restriction:
# truth is only reachable when the largest group IS the truth formula (70/100).
g = pd.DataFrame(json.loads((W / "formula_groups.json").read_text(encoding="utf-8"))["rows"])
print("\nlargest group == truth formula:", int(g.top1_is_truth.sum()), "/", len(g))
m = g.top1_is_truth.values
r = pd.to_numeric(df.rank_model_truthformula, errors="coerce").values
ub = np.mean([1.0 / (2 * x) if (m[i] and pd.notna(x) and 1 <= x <= 5) else 0.0 for i, x in enumerate(r)])
print(f"upper bound on 5-slot gain from largest-group restriction: {0.4*Q*ub:+.4f}")

# what would a perfect formula oracle need to reach +0.015?
print("\noracle merge5 gain (model / blend): see formula_analyze.txt")
print("flat board translation: gain = 0.4*(796/897)*merge MRR")
