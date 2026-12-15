import pandas as pd, numpy as np
from pathlib import Path
R = Path(r"C:/Users/adity/Downloads/Enveda")
d = pd.read_parquet(R/"analysis/deepseek/work/ag_buckets2_rows.parquet")
print(d.shape, list(d.columns))
print(d.bucket.value_counts().to_dict())
c = d[(d.bucket=="C_in_25_not_rank1")]
print("C", len(c), "r2_v!=1", int((c.r2_v!=1).sum()), "r2_v==1", int((c.r2_v==1).sum()))
c0 = c[c.r2_v != 1]
print(c0.ship.value_counts().sort_index().to_dict())
print("mass bins", c0.mass_bin.value_counts().to_dict())
print("pol", c0.pol.value_counts().to_dict())
print("adduct", c0.adduct.value_counts().to_dict())
print("styles", c0.pol.value_counts().to_dict())
try:
    import rdkit
    print("rdkit", rdkit.__version__)
except Exception as e:
    print("no rdkit", e)
