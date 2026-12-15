import json
from pathlib import Path

import pandas as pd

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
b = pd.DataFrame(json.loads((W / "formula_bench.json").read_text(encoding="utf-8"))["rows"])
miss = [r.key for r in b.itertuples(index=False) if r.truth_formula not in r.formula_scores]
print("windows missing truth formula from formula_scores:", len(miss), miss)
for r in b.itertuples(index=False):
    if r.key in miss:
        print(r.key, "truth_formula=", r.truth_formula, "n_formulas=", r.n_formulas,
              "n scores=", len(r.formula_scores))
        print("  sample keys:", list(r.formula_scores)[:3])
