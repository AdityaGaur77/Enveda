import pandas as pd
from pathlib import Path
R = Path(r"C:\Users\adity\Downloads\Enveda")
e = pd.read_parquet(R / "work/out_v69-fair0/eng1_rows.parquet")
print("eng1_rows", e.shape)
print(e.dtypes.to_string())
print(e.head(4).to_string())
print("\nmid count", e.mid.nunique())
