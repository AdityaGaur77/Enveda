from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
c3 = pd.read_parquet(ROOT / "analysis/deepseek/work/big_presence_class3_pool.parquet")
sp = pd.read_parquet(ROOT / "ext/sanpier__casmi-spectrum-model-v1/molecules.parquet")
val = set(sp.loc[sp.split == "validation", "key"].astype(str))
c3["key"] = c3.key.astype(str)
tim = c3[c3.inst.astype(str).str.contains("tims", case=False) & c3.pc]
print("class3 rows", len(c3), "tims in PubChem tier", len(tim))
print("tims in sanpier validation", tim.key.isin(val).sum())
print("all class3 in sanpier validation", c3.key.isin(val).sum())
print("sanpier validation rows", len(val))
print("tims pc mass quantiles", tim.mass.quantile([0, .1, .5, .9, 1]).to_dict())
print("sample held-out keys", tim.loc[tim.key.isin(val), "key"].head(10).tolist())
print("sample held-out masses", tim.loc[tim.key.isin(val), "mass"].head(10).tolist())
for rel in ["pc_mass.npy", "pc_off.npy", "pc_smiles.npy"]:
    arr = np.load(ROOT / "ext/ahmedberatozer__casmi26-pubchem-tier" / rel, mmap_mode="r")
    print(rel, arr.shape, arr.dtype, arr.nbytes / 1e9)
for rel in ["pc_ik14.npy", "pc_lsid.npy", "pc_lpmid.npy"]:
    arr = np.load(ROOT / "ext/dmitriigluzdov__casmi26-pubchem-popularity-prior" / rel, mmap_mode="r")
    print(rel, arr.shape, arr.dtype, arr.nbytes / 1e9)
