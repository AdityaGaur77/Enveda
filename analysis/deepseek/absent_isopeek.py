import json
import pathlib

import pandas as pd

R = pathlib.Path(r"C:\Users\adity\Downloads\Enveda")
b = json.loads((R / "work/isobench/bench.json").read_text(encoding="utf-8"))
print(type(b), len(b))
if isinstance(b, dict):
    print(list(b.keys())[:20])
    for k, v in list(b.items())[:3]:
        print(k, type(v), (len(v) if hasattr(v, "__len__") else v))
elif isinstance(b, list):
    print(json.dumps(b[0], indent=1)[:1500])

for f in R.glob("work/isobench/*.json"):
    print(f.name, f.stat().st_size)
for f in R.glob("work/isobench/*.parquet"):
    print(f.name, f.stat().st_size)
