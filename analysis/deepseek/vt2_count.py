import pandas as pd

t = pd.read_parquet(r"C:\Users\adity\Downloads\Enveda\data\test.parquet")
print("rows", len(t), "molecules", t.molecule_id.nunique())
print("cols", t.columns.tolist())
