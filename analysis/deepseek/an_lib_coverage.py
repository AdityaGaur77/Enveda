"""Upper bound for the external library: do ext structures appear in the ±10 ppm tier at all?

An ext neighbour can only vote for a candidate that exists in the query's tier. So even a perfect
cosine-1.0 external neighbour is useless if its structure is absent from the window. Counts, per bench
molecule, how many tier structures are ext-only structures (not in train), and how many tier structures
the ext files could add relative to train.
"""
import numpy as np
import pandas as pd

R = r"C:/Users/adity/Downloads/Enveda"
PC = f"{R}/ext/ahmedberatozer__casmi26-pubchem-tier"
POP = f"{R}/ext/dmitriigluzdov__casmi26-pubchem-popularity-prior"
W = f"{R}/analysis/deepseek/work"
PPM = 10.0

mass = np.load(f"{PC}/pc_mass.npy", mmap_mode="r")
off = np.load(f"{PC}/pc_off.npy", mmap_mode="r")
buf = np.load(f"{PC}/pc_smiles.npy", mmap_mode="r")
ik = np.load(f"{POP}/pc_ik14.npy", mmap_mode="r")

ext = pd.read_parquet(f"{W}/anlib/ext_struct.parquet")
train = pd.read_parquet(f"{W}/anlib/train_full_struct.parquet")
ext_keys = set(ext.ik.astype(str))
train_keys = set(train.ik.astype(str))
print("ext structures", len(ext_keys), "train structures", len(train_keys))

pop = pd.read_parquet(f"{W}/big_depth_population.parquet")
rows = []
for r in pop.itertuples(index=False):
    t = float(r.mass)
    tol = t * PPM * 1e-6
    lo = int(np.searchsorted(mass, t - tol, "left"))
    hi = int(np.searchsorted(mass, t + tol, "right"))
    ks = [ik[lo + i].decode("ascii", "ignore") for i in range(max(0, hi - lo))]
    n = len(ks)
    ne = sum(1 for k in ks if k in ext_keys)
    nt = sum(1 for k in ks if k in train_keys)
    nadd = sum(1 for k in ks if k in ext_keys and k not in train_keys)
    rows.append((r.key, t, n, ne, nt, nadd))

D = pd.DataFrame(rows, columns=["key", "mass", "n_tier", "n_ext", "n_train", "n_ext_new"])
print(D[["n_tier", "n_ext", "n_train", "n_ext_new"]].describe().round(1).to_string())
print("\nmolecules with >=1 ext structure in tier:", int((D.n_ext > 0).sum()), "/", len(D))
print("molecules with >=1 ext-only structure in tier:", int((D.n_ext_new > 0).sum()), "/", len(D))
print("total ext-only tier structures:", int(D.n_ext_new.sum()), "of", int(D.n_tier.sum()), "tier rows")
print("median tier size", float(D.n_tier.median()))
D.to_parquet(f"{W}/anlib/ext_tier_coverage.parquet", index=False)
