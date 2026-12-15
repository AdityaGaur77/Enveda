import json
from pathlib import Path

p = Path(r"C:\Users\adity\Downloads\Enveda\work\isobench\scores_glacier_all.json")
d = json.loads(p.read_text())
print(type(d).__name__, len(d))
k = next(iter(d))
print("outer key", repr(k)[:80], "->", type(d[k]).__name__, len(d[k]))
v = d[k]
kk = next(iter(v))
print("inner key", repr(kk)[:80], "->", repr(v[kk])[:60])
ptr = Path(r"C:\Users\adity\Downloads\Enveda\work\isobench\features.parquet")
import pandas as pd
df = pd.read_parquet(ptr)
print("features cols", list(df.columns), "rows", len(df))
print("ids", df.mid.nunique(), df.smiles.nunique())
if isinstance(d[k], dict):
    inner = next(iter(v))
    print("inner id example in features?", inner in set(df.mid.head(400)))
