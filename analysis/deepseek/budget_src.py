from pathlib import Path

import numpy as np
import pandas as pd

R = Path(r"C:\Users\adity\Downloads\Enveda")
pm = pd.read_parquet(R / "ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet",
                     columns=["key", "formula", "mass", "src", "train_sid", "np_likeness"])
print("pool", pm.shape, "src counts:\n", pm.src.value_counts(dropna=False).head(15).to_string())
print("train_sid>=0", int((pm.train_sid >= 0).sum()))

tr = pd.read_parquet(R / "data/train.parquet", columns=["inchikey14", "ingest_lib", "ionization_mode", "adduct"])
print("\ntrain ingest_lib:\n", tr.ingest_lib.value_counts().head(10).to_string())
print("ionization:\n", tr.ionization_mode.value_counts(dropna=False).to_string())

for f in ("pc_mass.npy", "pc_off.npy", "pc_smiles.npy"):
    a = np.load(R / f"ext/ahmedberatozer__casmi26-pubchem-tier/{f}", mmap_mode="r")
    print(f, a.shape, a.dtype)

ck = pd.read_parquet(R / "ext/yangkuangou__coconut-2026-10-casmi26-keys/coconut_casmi26_keys.parquet")
print("\ncoconut keys", ck.shape, list(ck.columns))
lk = pd.read_parquet(R / "ext/lotus/lotus_ik14_counts.parquet")
print("lotus", lk.shape, list(lk.columns), lk.index.dtype)

import pickle
meta = pickle.load(open(R / "ext/prvsiyan__coconut-casmi26-candidates/coco_meta.pkl", "rb"))
print("\ncoco_meta type", type(meta))
try:
    print("len", len(meta), "first", list(meta)[:3] if isinstance(meta, dict) else meta[:2])
except Exception as e:
    print(e)
