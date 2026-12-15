import numpy as np
import pandas as pd
from pathlib import Path
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator
from rdkit import DataStructs

RDLogger.DisableLog("rdApp.*")
ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"

pop = pd.read_parquet(W / "big_depth_population.parquet")
nb = pd.read_parquet(W / "analog_neighbors_smoke.parquet")
tr = pd.read_parquet(ROOT / "data/train.parquet", columns=["inchikey14", "normalized_smiles"])
tr["inchikey14"] = tr.inchikey14.astype(str)
truth_smi = tr.drop_duplicates("inchikey14").set_index("inchikey14").normalized_smiles.to_dict()
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)

def fp(s):
    m = Chem.MolFromSmiles(str(s))
    if m is None:
        return None
    Chem.RemoveStereochemistry(m)
    return gen.GetFingerprint(m)

keys = nb.key.unique()[:3]
for k in keys:
    ts = truth_smi.get(str(k))
    print("\n=== query", k, "truth smiles", ts)
    tf = fp(ts)
    g = nb[nb.key == k].reset_index(drop=True)
    for r in g.head(12).itertuples():
        m = fp(r.smiles)
        t = DataStructs.TanimotoSimilarity(tf, m) if (tf is not None and m is not None) else float("nan")
        print(f"  rank {r.prank:2d} modcos {r.modcos:.3f} nmatch {r.nmatch:3d} delta {r.delta:8.1f} Tani {t:.3f} {r.smiles[:80]}")
