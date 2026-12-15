import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"

tr = pq.read_table(ROOT / "data/train.parquet",
                   columns=["ingest_lib", "inchikey14", "instrument_type", "adduct", "ionization_mode",
                            "normalized_smiles", "molecular_formula"]).to_pandas()
print("train", tr.shape)
print("--- ingest_lib")
print(tr.ingest_lib.value_counts(dropna=False).head(30).to_string())
print("--- instrument_type")
print(tr.instrument_type.value_counts(dropna=False).to_string())
print("--- adduct")
print(tr.adduct.value_counts(dropna=False).head(20).to_string())
print("--- unique ik14", tr.inchikey14.nunique())

te = pq.read_table(ROOT / "data/test.parquet",
                   columns=["molecule_id", "instrument_type", "adduct", "ionization_mode"]).to_pandas()
print("=" * 70)
print("test", te.shape, "molecule ids", te.molecule_id.nunique())
print("--- instrument_type")
print(te.instrument_type.value_counts(dropna=False).to_string())
print("--- adduct")
print(te.adduct.value_counts(dropna=False).head(20).to_string())
print("--- ionization")
print(te.ionization_mode.value_counts(dropna=False).to_string())

pop = pd.read_parquet(W / "big_depth_population.parquet")
keys = set(pop.key.astype(str))
m = tr["inchikey14"].astype(str).isin(keys)
print("=" * 70)
print("bench keys", len(keys), "found in train rows", m.sum())
print("bench ingest_lib mix (row-weighted):")
print(tr.loc[m, "ingest_lib"].value_counts(dropna=False).to_string())
print("bench instrument mix:")
print(tr.loc[m, "instrument_type"].value_counts(dropna=False).to_string())
print("bench adduct mix:")
print(tr.loc[m, "adduct"].value_counts(dropna=False).head(15).to_string())
# per-key ingest lib (first)
bk = tr.loc[m].drop_duplicates("inchikey14")[["inchikey14", "ingest_lib", "instrument_type"]]
print("bench keys by ingest_lib (dedup key):")
print(bk.ingest_lib.value_counts(dropna=False).to_string())
