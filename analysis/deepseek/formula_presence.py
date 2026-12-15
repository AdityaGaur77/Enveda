import json
from pathlib import Path

import pandas as pd

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
b = pd.DataFrame(json.loads((W / "formula_bench.json").read_text(encoding="utf-8"))["rows"])
present = [r.truth_formula in r.formula_scores for r in b.itertuples(index=False)]
print("truth formula present in formula_scores:", sum(present), "/", len(b))
print("min n_truth_keys:", int(b.n_truth_keys.min()), "min n_keys:", int(b.n_keys.min()))
print("f_rank_adj non-null:", int(pd.to_numeric(b.f_rank_adj, errors='coerce').notna().sum()), "/", len(b))
