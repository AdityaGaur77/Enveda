import pandas as pd
import pyarrow.parquet as pq
from pathlib import Path

R = Path(r"C:\Users\adity\Downloads\Enveda")
c3 = pd.read_csv(R / "analysis/deepseek/big_depth_alias_keys.csv", dtype=str, nrows=3)
print("alias cols", list(c3.columns))
print(c3.to_string()[:500])
pf = pq.ParquetFile(R / "data/train.parquet")
print("train cols", pf.schema_arrow.names)
