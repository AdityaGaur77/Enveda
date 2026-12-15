from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
folds = pd.read_parquet(ROOT / "ext/dmitriigluzdov__casmi26-identity-disjoint-validation-folds/structures.parquet", columns=["inchikey14", "scorer_key", "smiles", "libs"])
train = pq.read_table(ROOT / "data/train.parquet", columns=["ingest_lib", "inchikey14"]).to_pandas().drop_duplicates()
train_keys = set(train.inchikey14.dropna().astype(str))
fold_keys = set(folds.inchikey14.dropna().astype(str))
fold_scorer = set(folds.scorer_key.dropna().astype(str))
print("fold", len(folds), "keys", len(fold_keys), "scorer", len(fold_scorer))
print("train keys", len(train_keys), "overlap raw", len(train_keys & fold_keys), "train covered scorer", len(train_keys & fold_scorer))
for lib in sorted(train.ingest_lib.unique()):
    keys = set(train.loc[train.ingest_lib == lib, "inchikey14"].dropna().astype(str))
    print(lib, len(keys), "raw overlap", len(keys & fold_keys), "scorer overlap", len(keys & fold_scorer))
print("fold libs enveda?", folds.libs.astype(str).str.contains("enveda").value_counts().to_dict())
print("fold scorer != raw", int((folds.inchikey14 != folds.scorer_key).sum()))
