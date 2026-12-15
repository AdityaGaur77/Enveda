"""Baselines for formula.md: rank the truth formula by group size (the trivial prior),
and compare predictor accuracy + restricted-tier gain against it."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
g = pd.DataFrame(json.loads((W / "formula_groups.json").read_text(encoding="utf-8"))["rows"])
g["size_rank"] = [sorted(r.formula_groups.values(), reverse=True).index(r.formula_groups[r.truth_formula]) + 1
                  if r.truth_formula in r.formula_groups else None for r in g.itertuples(index=False)]
sr = pd.to_numeric(g.size_rank, errors="coerce")
print("truth formula rank by group size (largest first):")
print(f"  top1 {float((sr==1).mean()):.3f}  top3 {float((sr<=3).mean()):.3f}  "
      f"top5 {float((sr<=5).mean()):.3f}  median {sr.median():.0f}")
print(g.size_rank.describe().to_string())

b = pd.DataFrame(json.loads((W / "formula_bench.json").read_text(encoding="utf-8"))["rows"])
fr = pd.to_numeric(b.f_rank_adj, errors="coerce")
print("\nMS/MS explanation predictor:")
print(f"  top1 {float((fr==1).mean()):.3f}  top3 {float((fr<=3).mean()):.3f}  median {fr.median():.0f}")
print("\nrandom baseline 1/38.8 = 0.026")

# how often do the two agree?
both = sr.notna() & fr.notna()
print("\nagreement top1 (size vs MS/MS):", float(((sr==1)&(fr==1))[both].mean()))
print("windows where size-prior top1 is truth but MS/MS top1 is not:",
      int(((sr==1)&(fr!=1))[both].sum()))
print("windows where MS/MS top1 is truth but size-prior is not:",
      int(((sr!=1)&(fr==1))[both].sum()))

# truth formula's share of the window vs its rank
print("\ntruth share when truth formula is the largest group:",
      float(g[g.top1_is_truth].truth_share_keys.median()),
      "when not:", float(g[~g.top1_is_truth].truth_share_keys.median()))
