"""Does the train formula equal the pool structure's RDKit formula, and is it present in the window?"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
b = pd.DataFrame(json.loads((W / "formula_bench.json").read_text(encoding="utf-8"))["rows"])
miss = []
for r in b.itertuples(index=False):
    if r.truth_formula not in r.formula_scores:
        miss.append((r.key, r.truth_formula, r.f_rank_adj, r.n_formulas))
print("windows without the train formula string in the candidate dict:", len(miss))
for m in miss[:12]:
    print("  ", m)
print("\nf_rank_adj nulls:", int(pd.to_numeric(b.f_rank_adj, errors="coerce").isna().sum()))
print("n_formulas vs len(formula_scores) mismatches:",
      int((b.n_formulas != b.formula_scores.apply(len)).sum()))
