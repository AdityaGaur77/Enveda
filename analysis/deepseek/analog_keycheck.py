import numpy as np
import pandas as pd
from pathlib import Path
import importlib.util

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"
pop = pd.read_parquet(W / "big_depth_population.parquet")
tr = pd.read_parquet(ROOT / "data/train.parquet", columns=["inchikey14", "normalized_smiles"])
tmap = {}
for r in tr.itertuples(index=False):
    tmap.setdefault(str(r.inchikey14), str(r.normalized_smiles))

# reuse skey from analog_neighbors
spec = importlib.util.spec_from_file_location("an", ROOT / "analysis/deepseek/analog_neighbors.py")
an = importlib.util.module_from_spec(spec)
spec.loader.exec_module(an)

n_same = 0
for r in pop.head(20).itertuples(index=False):
    ts = tmap.get(str(r.key))
    sk = an.skey(ts) if ts else ""
    same = sk == str(r.sanpier_key)
    n_same += same
    print(r.key, "sanpier", r.sanpier_key, "skey", sk, "match", same)
print("match", n_same, "/20")
