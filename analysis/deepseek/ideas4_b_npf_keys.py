from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "analysis/deepseek/p524_kaggle_out"
path = OUT / "natural_product_knowledge_table/natural_products.parquet"
df = pd.read_parquet(path, columns=["ik14", "scorer_key", "smiles", "np_pathway"])
keys = ["QEYDBBDMWLUESL", "KAXRVHNVGBINMF", "YUBQMFWPMFSWRT", "QAXQCJUKIZBTFQ"]
for key in keys:
    hit = df[(df.ik14 == key) | (df.scorer_key == key)]
    print("\nKEY", key, "rows", len(hit))
    print(hit.to_string(index=False))

print("\nTABLE ik14 != scorer_key", int((df.ik14 != df.scorer_key).sum()), "/", len(df))
