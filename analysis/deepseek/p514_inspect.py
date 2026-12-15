"""Inspect the isobench artifacts: what per-molecule re-scores and candidate lists exist."""
import json
import os

import pandas as pd

D = r"C:\Users\adity\Downloads\Enveda\work\isobench"

for f in sorted(os.listdir(D)):
    p = os.path.join(D, f)
    if not os.path.isfile(p):
        continue
    print(f"{f:28s} {os.path.getsize(p):10d}")
    if f.endswith(".json"):
        try:
            o = json.load(open(p))
        except Exception as e:
            print("   unreadable", e)
            continue
        if isinstance(o, dict):
            ks = list(o)[:3]
            print(f"   dict n={len(o)} keys={ks}")
            if ks:
                v = o[ks[0]]
                print(f"   sample[{ks[0]}] = {str(v)[:200]}")
        elif isinstance(o, list):
            print(f"   list n={len(o)} first={str(o[0])[:200]}")

try:
    f = pd.read_parquet(os.path.join(D, "features.parquet"))
    print("features shape", f.shape)
    print("cols", list(f.columns)[:50])
    print(f.head(3).to_string()[:1500])
except Exception as e:
    print("features.parquet", e)
