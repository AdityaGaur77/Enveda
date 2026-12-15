import pandas as pd

pm = pd.read_parquet(r"C:\Users\adity\Downloads\Enveda\ext\ahmedberatozer__casmi26-v2-pool\pool_meta.parquet")
print("pool_meta", pm.shape)
print(list(pm.columns))
print(pm.head(3).to_string())
