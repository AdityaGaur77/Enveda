import json, numpy as np, pandas as pd
from pathlib import Path
R = Path(r"C:\Users\adity\Downloads\Enveda")
W = R / "analysis/deepseek/work"
b = json.loads((W / "big_depth_bench.json").read_text())
print("keys:", list(b.keys()))
rows = pd.DataFrame(b["rows"])
print(rows.shape, list(rows.columns))
print(rows.head(5).to_string())
print("errors:", rows.get("error").value_counts().to_dict() if "error" in rows else None)
print("rank_model notna vs <=5:", rows.rank_model.notna().sum(), (rows.rank_model<=5).sum(), (rows.rank_model<=25).sum())
