import pandas as pd
from pathlib import Path
R=Path(r"C:/Users/adity/Downloads/Enveda")
t=pd.read_parquet(R/"data/test.parquet")
print(t.shape, list(t.columns))
print(t.dtypes.to_string())
print(t.head(2).to_string()[:1500])
d=pd.read_parquet(R/"analysis/deepseek/work/iso75_pairs.parquet")
mids=set(d.mid)
idc=[c for c in t.columns if "mol" in c.lower()]
print("id cols",idc)
for c in idc:
    print(c, "of75", len(set(t[c].astype(str))&mids))
