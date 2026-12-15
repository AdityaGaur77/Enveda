import pandas as pd
from pathlib import Path
R=Path(r"C:/Users/adity/Downloads/Enveda")
d=pd.read_parquet(R/"analysis/deepseek/work/iso75_pairs.parquet")
v=pd.read_parquet(R/"work/validation_intel/visible_test_truth.parquet")
print(v.shape, v.inchikey14.nunique())
tk=set(d.t_key.astype(str)); ik=set(d.i_key.astype(str))
print("truth keys in visible", len(tk & set(v.inchikey14)))
print("impostor keys in visible", len(ik & set(v.inchikey14)))
# do judge keys map through rank_rows key -> visible?
sub=v[v.inchikey14.isin(tk)]
print(sub.head().to_string())
print("visible mols for truth keys", sub.molecule_id.nunique())
