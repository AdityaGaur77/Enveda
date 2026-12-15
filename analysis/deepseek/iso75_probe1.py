import pandas as pd, json
from pathlib import Path
R = Path(r"C:/Users/adity/Downloads/Enveda")
rk = pd.read_parquet(R/"work/out_v69-fair0/rank_rows.parquet")
print("rank_rows shape", rk.shape)
print(list(rk.columns))
print(rk.dtypes.to_string())
print(rk.head(4).to_string())
print("\nkey sample:", rk.key.head(5).tolist())
print("key lens:", rk.key.astype(str).str.len().value_counts().to_dict())
print("\nsmiles sample:", rk.smiles.head(3).tolist() if "smiles" in rk else "NO smiles col")
