import json
from pathlib import Path

import numpy as np
import pandas as pd

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
b = pd.DataFrame(json.loads((W / "formula_bench.json").read_text(encoding="utf-8"))["rows"])
g = pd.DataFrame(json.loads((W / "formula_groups.json").read_text(encoding="utf-8"))["rows"]).set_index("key").loc[b.key]
b["big_is_truth"] = g.top1_is_truth.to_numpy()
r = pd.to_numeric(b.rank_model_truthformula, errors="coerce")
print("oracle truths at <=5:")
print(b.loc[r <= 5, ["key", "n_keys", "n_truth_keys", "rank_model_truthformula", "big_is_truth"]].to_string(index=False))
print("\noracle truths at <=25:")
print(b.loc[r <= 25, ["key", "n_keys", "n_truth_keys", "rank_model_truthformula", "big_is_truth"]].to_string(index=False))
print("\nbig_is_truth among oracle<=5:", int(b.loc[r <= 5, "big_is_truth"].sum()), "/", int((r <= 5).sum()))
print("big_is_truth among oracle<=25:", int(b.loc[r <= 25, "big_is_truth"].sum()), "/", int((r <= 25).sum()))
