import pandas as pd
import pyarrow.parquet as pq
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
K = pd.read_parquet(ROOT / "work/siteloc/keys.parquet")
print(K.shape, list(K.columns))
print(K.head(3).to_string())
print("smiles null", K.smiles.isna().sum())
print("key dtype", K.key.dtype)

# light train metadata only
tr = pq.read_table(ROOT / "data/train.parquet", columns=["ingest_lib", "inchikey14"]).to_pandas()
src = tr.drop_duplicates("inchikey14").set_index("inchikey14").ingest_lib
print("unique keys", len(src))
print(src.value_counts().to_string())
