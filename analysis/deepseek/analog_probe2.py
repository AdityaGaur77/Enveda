import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"

pop = pd.read_parquet(W / "big_depth_population.parquet")
sp = pd.read_parquet(W / "big_depth_tims_spectra.parquet")
print("pop", len(pop), "keys", pop.key.nunique(), "sanpier_key null", pop.sanpier_key.isna().sum())
print(pop.head(3).to_string())

# per-key adduct composition
rows = []
for k, g in sp.groupby("inchikey14"):
    vc = g.adduct.astype(str).value_counts()
    rows.append(dict(key=k, n=len(g), n_h=vc.get("[M+H]+", 0), n_m=vc.get("[M-H]-", 0),
                     top_ad=vc.index[0], top_n=int(vc.iloc[0])))
R = pd.DataFrame(rows)
print("\nkeys with [M+H]+", (R.n_h > 0).sum(), "with [M-H]-", (R.n_m > 0).sum(),
      "with either", ((R.n_h > 0) | (R.n_m > 0)).sum(), "of", len(R))
print("top adduct distribution", R.top_ad.value_counts().to_dict())
print("keys with >3 spectra", (R.n > 3).sum())

# library coverage
L = np.load(ROOT / "work/siteloc/lib.npz")
K = pd.read_parquet(ROOT / "work/siteloc/keys.parquet")
libkeys = set(K.key.astype(str))
print("\nlib keys", len(libkeys), "query keys in lib", len(set(pop.key.astype(str)) & libkeys))
print("lib spectra", len(L["key"]))

# train overall unique keys
tr = pd.read_parquet(ROOT / "data/train.parquet", columns=["inchikey14"])
print("train unique keys", tr.inchikey14.nunique(), "rows", len(tr))

# instrument of query spectra
print("\nquery instruments", sp.instrument_type.astype(str).value_counts().to_dict())
print("query rows per key", sp.groupby("inchikey14").size().describe().to_dict())
