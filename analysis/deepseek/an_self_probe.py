"""Probe: bench schema, query-query spectral overlap, base rank-1 sanity, truth SMILES."""
import sys
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
WORK = ROOT / "analysis/deepseek/work"

pop = pd.read_parquet(WORK / "big_depth_population.parquet")
sp = pd.read_parquet(WORK / "big_depth_tims_spectra.parquet")
print("pop", pop.shape, list(pop.columns))
print(pop.head(3).to_string())
print("sp", sp.shape, list(sp.columns))
print(sp.head(2).to_string()[:800])
print("n keys pop", pop.key.nunique(), "sp", sp.inchikey14.nunique())
print("overlap", len(set(pop.key.astype(str)) & set(sp.inchikey14.astype(str))))
for c in ("smiles", "inchikey", "formula", "mass", "sanpier_key", "key"):
    if c in pop:
        print(c, "nulls", int(pop[c].isna().sum()), "sample", str(pop[c].dropna().iloc[0])[:90])
