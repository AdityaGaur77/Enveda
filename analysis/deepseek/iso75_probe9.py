import pandas as pd
from pathlib import Path
R=Path(r"C:/Users/adity/Downloads/Enveda")
t=pd.read_parquet(R/"data/test.parquet",columns=["molecule_id","adduct","precursor_mz"])
print(t.molecule_id.head(10).tolist())
print(t.molecule_id.astype(str).str.len().value_counts().head())
d=pd.read_parquet(R/"analysis/deepseek/work/iso75_pairs.parquet")
print(d.mid.head(10).tolist())
print("test mids n", t.molecule_id.nunique())
