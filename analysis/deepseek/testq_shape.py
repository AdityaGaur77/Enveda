import pandas as pd

d = pd.read_parquet(r"C:\Users\adity\Downloads\Enveda\data\test.parquet")
print(d.shape)
print(d.columns.tolist())
print("molecules", d.molecule_id.nunique())
print(d.head(3).to_string()[:1500])
