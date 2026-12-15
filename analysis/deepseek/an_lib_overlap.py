import numpy as np
import pandas as pd

R = r"C:/Users/adity/Downloads/Enveda"
tr = pd.read_parquet(f"{R}/data/train.parquet", columns=["ingest_lib", "adduct", "inchikey14"])
tr = tr[tr.adduct.isin(["[M+H]+", "[M-H]-"])]
train_keys = set(tr.inchikey14.dropna().astype(str))
print("train scorable keys", len(train_keys))
pop = pd.read_parquet(f"{R}/analysis/deepseek/work/big_depth_population.parquet")
qk = set(pop.key.astype(str))
print("bench keys", len(qk), "in train scorable", len(qk & train_keys))
ev = set(tr.loc[tr.ingest_lib == "enveda-180", "inchikey14"].astype(str))
print("bench keys in enveda-180", len(qk & ev))

ex = pd.read_parquet(f"{R}/ext/extlibA/ext_meta.parquet")
ok = ex.adduct.isin(["[M+H]+", "[M-H]-"]) & ~ex.source_library.astype(str).str.contains("NIST", case=False)
ek = set(ex.loc[ok, "inchikey14"].astype(str))
print("\nextlibA scorable keys", len(ek), "new (not in train)", len(ek - train_keys),
      "hits a bench key", len(ek & qk), "bench key not in train but in ext", len((qk - train_keys) & ek))

mb = pd.read_parquet(f"{R}/ext/massbank/spectra.parquet", columns=["inchikey", "adduct"])
ok3 = mb.adduct.isin(["[M+H]+", "[M-H]-"])
mk = set(mb.loc[ok3, "inchikey"].dropna().astype(str))
print("massbank scorable keys", len(mk), "new (not in train)", len(mk - train_keys),
      "new (not in train, not in extlibA)", len(mk - train_keys - ek),
      "hits a bench key", len(mk & qk))

# per-key: does a new key ever appear in the 60-neighbour lists of the bench?
nb = pd.read_parquet(f"{R}/analysis/deepseek/work/analog_deployed_neighbors.parquet")
nkeys = set(nb.libkey.astype(str))
print("\nbaseline deployed neighbours: rows", len(nb), "distinct libkeys", len(nkeys))
print("neighbour keys that are extlibA-new", len(nkeys & (ek - train_keys)))
print("neighbour keys that are massbank-new", len(nkeys & (mk - train_keys - ek)))
