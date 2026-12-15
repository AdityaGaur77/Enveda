import sys, time
import numpy as np, pandas as pd
sys.path.insert(0, r"C:\Users\adity\Downloads\Enveda\ext\ahmedberatozer__casmi26-v4b-models\code")
from casmi import chem, derive as D

pm = pd.read_parquet(r"C:\Users\adity\Downloads\Enveda\ext\ahmedberatozer__casmi26-v2-pool\pool_meta.parquet")
print("pool", pm.shape, list(pm.columns))
print(pm.head(2).to_string())
print("mass range", pm.mass.min(), pm.mass.max())
print("MASS keys", sorted(chem.MASS)[:20])
print("neutral_mass", chem.neutral_mass(np.array([380.106]), ['[M+H]+']))
print("n transforms", len(D._TRANSFORMS))
c = D.matching_transforms(0.0, tol=0.003, max_steps=2)
print("combos @0 delta", len(c), c[:5])
allc = D._combos(2)
print("all combos", len(allc))
import collections
masses = collections.Counter(round(m, 4) for _, m in allc)
print("distinct combo deltas", len(masses), "top", masses.most_common(5))
