from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
path = ROOT / "ext/dmitriigluzdov__casmi26-identity-disjoint-validation-folds/structures.parquet"
print(pq.read_schema(path))
df = pd.read_parquet(path)
print(df.shape)
print(df.head().to_string())
for key in ["QEYDBBDMWLUESL", "KAXRVHNVGBINMF", "YUBQMFWPMFSWRT", "QAXQCJUKIZBTFQ"]:
    hit = df[(df.astype(str).apply(lambda col: col == key).any(axis=1))]
    print("KEY", key, len(hit))
    print(hit.to_string(index=False))
