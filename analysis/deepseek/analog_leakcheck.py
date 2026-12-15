import numpy as np
import pandas as pd
from pathlib import Path
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator, DataStructs

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"
RDLogger.DisableLog("rdApp.*")
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
pop = pd.read_parquet(W / "big_depth_population.parquet")
nb = pd.read_parquet(W / "analog_neighbors_smoke.parquet")

tr = pd.read_parquet(ROOT / "data/train.parquet", columns=["inchikey14", "normalized_smiles", "adduct", "precursor_mz"])
tmap = {}
for r in tr.itertuples(index=False):
    k = str(r.inchikey14)
    if k not in tmap:
        tmap[k] = r.normalized_smiles

def fp(smi):
    m = Chem.MolFromSmiles(str(smi))
    if m is None:
        return None
    Chem.RemoveStereochemistry(m)
    return gen.GetFingerprint(m)

for key in nb.key.unique():
    trow = pop[pop.key == key].iloc[0]
    tsmi = tmap.get(str(key))
    tkey = str(key)
    san = str(trow.sanpier_key)
    print("=" * 80)
    print("query", key, "sanpier", san)
    print("truth smiles", tsmi)
    tfp = fp(tsmi) if tsmi else None
    sub = nb[nb.key == key].head(12)
    for r in sub.itertuples(index=False):
        afp = fp(r.smiles)
        t = DataStructs.TanimotoSimilarity(tfp, afp) if (tfp is not None and afp is not None) else float("nan")
        print(f"  {r.prank:2d} {r.libkey} modcos {r.modcos:.3f} nm {r.nmatch:2d} delta {r.delta:8.2f} tan {t:.3f} {r.smiles}")
