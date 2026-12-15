"""Check the size-bias direction of the explanation score before writing the report."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
b = pd.DataFrame(json.loads((W / "formula_bench.json").read_text(encoding="utf-8"))["rows"])
g = pd.DataFrame(json.loads((W / "formula_groups.json").read_text(encoding="utf-8"))["rows"]).set_index("key").loc[b.key]
fr = pd.to_numeric(b.f_rank_adj, errors="coerce")

print("median truth-group keys by predicted formula rank bin:")
for lo, hi in ((1, 1), (2, 3), (4, 5), (6, 10), (11, 20), (21, 999)):
    m = (fr >= lo) & (fr <= hi)
    print(f"  f_rank {lo:>2}-{hi:<3} n={int(m.sum()):3d} median truth keys "
          f"{b.loc[m, 'n_truth_keys'].median():8.0f}  median predicted-top1 group "
          f"{b.loc[m, 'n_top1'].median():7.0f}")

print("\npredicted top-1 group size vs truth group size, by whether the top1 is truth:")
for flag in (True, False):
    m = (fr == 1) == flag
    print(f"  top1_is_truth={flag}: n={int(m.sum())} pred group median {b.loc[m,'n_top1'].median():.0f} "
          f"truth group median {b.loc[m,'n_truth_keys'].median():.0f}")

# rank of the truth formula by group size (1 = biggest)
size_rank = []
for r in b.itertuples(index=False):
    fg = g.loc[r.key].formula_groups
    if r.truth_formula in fg:
        size_rank.append(sorted(fg.values(), reverse=True).index(fg[r.truth_formula]) + 1)
    else:
        size_rank.append(np.nan)
b["size_rank"] = size_rank
print("\nspearman(f_rank_adj, truth size_rank) =",
      b[["f_rank_adj", "size_rank"]].corr(method="spearman").iloc[0, 1].round(3))
print("mean truth size_rank by f_rank<=3 / >3:",
      b.loc[fr <= 3, "size_rank"].median(), b.loc[fr > 3, "size_rank"].median())
print("\nwindows where predicted top1 group is bigger than 1,000 keys:", int((b.n_top1 > 1000).sum()))
print("windows where predicted top1 group is < 50 keys:", int((b.n_top1 < 50).sum()))
