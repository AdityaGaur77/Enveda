"""BR_TOP: audit external dehydration-adduct queries before building a priced bench.
Read-only apart from work/br_top_h2o_probe.json. No model scores or candidate ranks are read here.
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd

R = Path(r"C:/Users/adity/Downloads/Enveda")
W = R / "analysis/deepseek/work"
WATER = ["[M-H2O+H]+", "[M-2H2O+H]+", "[M-H2O-H]-"]

meta = pd.read_parquet(R / "ext/extlib2/ext2_meta.parquet")
print("meta", meta.shape)
print("columns", list(meta.columns))
print("water adduct counts", meta.adduct.value_counts().reindex(WATER, fill_value=0).to_dict())
ins = meta.instrument.astype(str).str.lower()
istof = ins.str.contains("tof") | ins.str.contains("qft") | ins.str.contains("itft")
w = meta[meta.adduct.isin(WATER) & istof & meta.normalized_smiles.notna()].copy()
print("TOF water rows", len(w), "molecules", w.inchikey14.nunique())
print("by adduct", w.adduct.value_counts().to_dict())
print("by instrument", w.instrument.value_counts().head(20).to_dict())
print("by source", w.source.value_counts().head(20).to_dict())

# Raw train exclusion first; canonical exclusion is applied by the query builder.
train_keys = set(pd.read_parquet(R / "data/train.parquet", columns=["inchikey14"]).inchikey14.astype(str))
w = w[~w.inchikey14.astype(str).isin(train_keys)]
print("raw-train-clean water rows", len(w), "molecules", w.inchikey14.nunique())
print("raw-clean by adduct", w.adduct.value_counts().to_dict())
print("raw-clean by source", w.source.value_counts().head(20).to_dict())
print("raw-clean sample", w[["inchikey14", "adduct", "instrument", "source", "precursor_mz"]].head(10).to_string(index=False))

out = dict(meta_rows=len(meta), tof_water_rows=int(len(meta[meta.adduct.isin(WATER) & istof])),
           raw_clean_rows=len(w), raw_clean_molecules=int(w.inchikey14.nunique()),
           raw_clean_by_adduct=w.adduct.value_counts().to_dict(),
           raw_clean_by_source=w.source.value_counts().to_dict())
json.dump(out, open(W / "br_top_h2o_probe.json", "w"), indent=1)
