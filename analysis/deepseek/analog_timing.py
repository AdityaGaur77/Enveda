import json
from pathlib import Path
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
d = json.loads((ROOT / "analysis/deepseek/work/big_depth_bench.json").read_text())
df = pd.DataFrame(d["rows"])
print("cols", df.columns.tolist())
for c in ["n_rows", "n_unique", "secs", "t_fp", "t_model", "n_ok"]:
    if c in df:
        print(c, df[c].describe().to_dict())
print("\nper-mol secs total", df.secs.sum(), "fp total", df.t_fp.sum(), "model total", df.t_model.sum())
print("truth rows present", df.rank_pop.notna().sum())
print(df.head(3).to_string())
