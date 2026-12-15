import pandas as pd
from pathlib import Path
R = Path(r"C:\Users\adity\Downloads\Enveda")
d = pd.read_parquet(R / "work/out_v66-sim0/rank_rows.parquet")
print(d.shape)
print(d.columns.tolist())
print(d.head(8).to_string())
print(d.dtypes.to_dict())
print("---- sim_truth")
s = pd.read_csv(R / "work/out_v66-sim0/sim_truth.csv")
print(s.shape, s.columns.tolist())
print(s.head(5).to_string())
