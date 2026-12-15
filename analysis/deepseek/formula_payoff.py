"""Where the payoff is: low-share windows are the only ones a formula can help, and how the
predictor does there."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
b = pd.DataFrame(json.loads((W / "formula_bench.json").read_text(encoding="utf-8"))["rows"])
g = pd.DataFrame(json.loads((W / "formula_groups.json").read_text(encoding="utf-8"))["rows"]).set_index("key").loc[b.key]
b["share"] = b.n_truth_keys / b.n_keys
b["big_is_truth"] = g.top1_is_truth.to_numpy()
fr = pd.to_numeric(b.f_rank_adj, errors="coerce")

lo = b.share < 0.25
print("low-share windows (truth formula < 25 % of the tier):", int(lo.sum()))
print("  predictor top1:", int(((fr == 1) & lo).sum()), "top3:", int(((fr <= 3) & lo).sum()),
      "top5:", int(((fr <= 5) & lo).sum()), "top10:", int(((fr <= 10) & lo).sum()))
print("  truth formula median rank there:", float(fr[lo].median()))
print("  oracle truth <=25 there:", int(((b.rank_model_truthformula <= 25) & lo).sum()))
print("  fraction of all oracle <=25 that are in low-share windows:",
      int(((b.rank_model_truthformula <= 25) & lo).sum()), "/", int((b.rank_model_truthformula <= 25).sum()))

hi = ~lo
print("\nhigh-share windows:", int(hi.sum()))
print("  predictor top1:", int(((fr == 1) & hi).sum()), "top3:", int(((fr <= 3) & hi).sum()))
print("  truth formula median rank there:", float(fr[hi].median()))
print("  oracle truth <=25 there:", int(((b.rank_model_truthformula <= 25) & hi).sum()))

print("\nperfect formula gain, split by share:")
Q = 0.4 * (796 / 897)


def rr(v):
    return np.array([1.0 / (2 * int(x)) if np.isfinite(x) and 1 <= x <= 5 else 0.0 for x in np.asarray(v, float)])


for name, m in (("low-share", lo), ("high-share", hi)):
    f = rr(b.loc[m, "rank_model_all"])
    o = rr(b.loc[m, "rank_model_truthformula"])
    print(f"  {name:10s} n={int(m.sum())} full {Q*f.mean():+.4f} oracle {Q*o.mean():+.4f} "
          f"delta {Q*(o.mean()-f.mean()):+.4f}")

print("\ntop-3 accuracy by share bin:")
bins = [0, .25, .5, .75, 1.01]
b["bin"] = pd.cut(b.share, bins, right=False)
print(b.groupby("bin", observed=True).apply(
    lambda x: pd.Series({"n": len(x), "top1": float((pd.to_numeric(x.f_rank_adj) == 1).mean()),
                         "top3": float((pd.to_numeric(x.f_rank_adj) <= 3).mean())}),
    include_groups=False).to_string())
