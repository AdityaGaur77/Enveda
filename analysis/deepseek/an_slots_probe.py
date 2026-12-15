import os
import pandas as pd
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
for p in ["work/out_v66-sim0/rank_rows.parquet", "work/out_v66-sim0"]:
    q = ROOT / p
    print(p, q.exists())
    if q.is_dir():
        print(sorted(os.listdir(q))[:20])

df = pd.read_parquet(ROOT / "work/out_v66-sim0/rank_rows.parquet")
print(df.shape)
print(df.columns.tolist())
print(df.head(3).to_string()[:4000])
