import numpy as np
import pandas as pd
from pathlib import Path
import collections

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
sp = pd.read_parquet(ROOT / "analysis/deepseek/work/big_depth_tims_spectra.parquet")
pop = pd.read_parquet(ROOT / "analysis/deepseek/work/big_depth_population.parquet")
print("spectra per key", sp.groupby("inchikey14").size().describe().to_dict())
print("keys with >=1 spec", sp.inchikey14.nunique(), "of", len(pop))
AD = ["[M+H]+", "[M-H]-", "[M+Na]+", "[M+NH4]+", "[M+CH2O2-H]-", "[M+K]+", "[M-H2O+H]+", "[M+Cl]-", "[M-2H2O+H]+", "[M-H2O-H]-"]
g = sp.groupby("inchikey14")
nlib = 0
rows = []
for k, d in g:
    haslib = d.adduct.isin(AD)
    rows.append((k, int(haslib.any()), int(haslib.sum()), len(d),
                 int(haslib.any() and (d[haslib].ms2_mzs.map(len).max() >= 5))))
r = pd.DataFrame(rows, columns=["key", "has_lib_adduct", "n_lib_adduct", "n_spec", "has_lib_5peaks"])
print("\nhas lib adduct:", r.has_lib_adduct.sum(), "/", len(r))
print("has lib adduct with >=5 peaks:", r.has_lib_5peaks.sum())
print("n_spec", r.n_spec.describe().to_dict())
print("\nadduct per key (first 15):")
for k, d in list(g)[:15]:
    print(k, d.adduct.value_counts().to_dict(), "peaks", d.ms2_mzs.map(len).tolist())
