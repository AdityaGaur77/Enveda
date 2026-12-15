import pandas as pd
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"
for n in ["big_depth_windows.parquet", "big_depth_population.parquet"]:
    df = pd.read_parquet(W / n)
    print(n, df.shape, df.columns.tolist())
    print(df.head(2).to_string()[:2000])
import json
j = json.loads((W/"big_depth_bench.json").read_text())
print(j.keys())
print(json.dumps(j.get("metrics",{}), indent=1)[:1000])
print("rows cols", list(pd.DataFrame(j["rows"]).columns)[:40])
