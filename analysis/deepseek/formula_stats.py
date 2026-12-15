"""Summarise work/formula_bench.json: formula top-1/top-3 accuracy, restored ranks, MRR, 5-slot gain."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
d = json.loads((W / "formula_bench.json").read_text(encoding="utf-8"))
df = pd.DataFrame(d["rows"])
print("n", len(df), "wall", d.get("wall"))
print(df[["n_rows", "n_keys", "n_formulas", "n_truth_keys", "f_rank_adj", "f_rank_raw",
          "rank_model_all", "rank_model_truthformula", "rank_model_top1", "n_top1",
          "rank_model_top3", "n_top3"]].describe().to_string())


def dist(col):
    v = pd.to_numeric(df[col], errors="coerce")
    if v.notna().sum() == 0:
        return "all null"
    return (f"n={int(v.notna().sum())} top1={float((v<=1).mean()):.3f} top3={float((v<=3).mean()):.3f} "
            f"top5={float((v<=5).mean()):.3f} top25={float((v<=25).mean()):.3f} "
            f"top60={float((v<=60).mean()):.3f} mrr25={float((1/v.where(v<=25)).fillna(0).mean()):.4f} "
            f"mrr60={float((1/v.where(v<=60)).fillna(0).mean()):.4f} median={float(v.median()):.0f}")


print("\n-- formula rank (f_rank_adj) --")
f = pd.to_numeric(df.f_rank_adj, errors="coerce")
print(f"top1={float((f==1).mean()):.3f} top3={float((f<=3).mean()):.3f} "
      f"top5={float((f<=5).mean()):.3f} top10={float((f<=10).mean()):.3f} median={float(f.median()):.0f}")

print("\n-- formula rank (f_rank_raw) --")
f = pd.to_numeric(df.f_rank_raw, errors="coerce")
print(f"top1={float((f==1).mean()):.3f} top3={float((f<=3).mean()):.3f} "
      f"top5={float((f<=5).mean()):.3f} top10={float((f<=10).mean()):.3f} median={float(f.median()):.0f}")

print("\n-- ranks --")
for c in ("rank_pop_all", "rank_model_all", "rank_blend_all",
          "rank_model_truthformula", "rank_blend_truthformula",
          "rank_model_top1", "rank_model_top3", "rank_blend_top1", "rank_blend_top3"):
    print(f"{c:28s}", dist(c))

# MRR@25 and 5-slot merge gain: PubChem tier rank r<=5 -> output rank 2r
Q = 796 / 897
for c in ("rank_model_all", "rank_model_truthformula", "rank_model_top1", "rank_model_top3",
          "rank_blend_all", "rank_blend_truthformula", "rank_blend_top1", "rank_blend_top3"):
    v = pd.to_numeric(df[c], errors="coerce")
    m = float(np.mean([1.0 / (2 * int(x)) if pd.notna(x) and x <= 5 else 0.0 for x in v]))
    print(f"{c:28s} merge5_mrr={m:.4f} gain={0.4*Q*m:+.4f}")

# how many windows does formula restriction leave large?
print("\ntop1 subset size:", df.n_top1.describe().to_string())
print("top3 subset size:", df.n_top3.describe().to_string())
print("truth keys:", df.n_truth_keys.describe().to_string())
print("truth formula rank==1:", int((pd.to_numeric(df.f_rank_adj, errors='coerce') == 1).sum()))
print("truth formula in top3:", int((pd.to_numeric(df.f_rank_adj, errors='coerce') <= 3).sum()))
