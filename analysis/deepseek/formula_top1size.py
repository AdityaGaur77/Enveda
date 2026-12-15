"""Sanity: sizes of the predicted formula groups (why n_top1 median is small)."""
import json
from pathlib import Path

import numpy as np
import pandas as pd

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
b = pd.DataFrame(json.loads((W / "formula_bench.json").read_text(encoding="utf-8"))["rows"])
b["usable"] = b.formula_scores.apply(lambda d: any(float(v) > -0.5 for v in d.values()))
print("n_top1 by usable:")
print(b.groupby("usable")["n_top1"].describe()[["count", "50%", "max"]].to_string())
print("\nn_top3 by usable:")
print(b.groupby("usable")["n_top3"].describe()[["count", "50%", "max"]].to_string())
print("\nsmallest 10 usable n_top1 rows:")
print(b[b.usable].nsmallest(10, "n_top1")[["key", "n_keys", "n_formulas", "n_top1", "f_rank_adj"]].to_string(index=False))
