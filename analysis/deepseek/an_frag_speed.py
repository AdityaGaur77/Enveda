import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
d = json.loads((W / "analog_deployed_w4.json").read_text())
rows = d["rows"]
nr = np.array([r["n_rows"] for r in rows])
print("n_rows percentiles", np.percentile(nr, [0, 25, 50, 75, 100]).round(0), "sum", int(nr.sum()))
print("n_analog hist", pd.Series([r.get("n_analog", 0) for r in rows]).value_counts().sort_index().to_dict())
print("secs median", np.median([r.get("secs", 0) for r in rows]))

from rdkit import Chem
from rdkit.Chem import rdFingerprintGenerator

gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
mol = Chem.MolFromSmiles("Cc1ccc(cc1)C(=O)Nc1cccc(c1)S(=O)(=O)N1CCN(CC1)C")
for b in mol.GetBonds():
    if b.GetBondType() != Chem.BondType.SINGLE:
        continue
    for piece in Chem.GetMolFrags(Chem.FragmentOnBonds(mol, [b.GetIdx()], addDummies=False), asMols=True):
        if piece.GetNumHeavyAtoms() < 4:
            continue
        fv = gen.GetFingerprintAsNumPy(piece).astype(np.float32)
        mvf = gen.GetFingerprintAsNumPy(mol).astype(np.float32)
        ok = bool(((mvf.astype(bool)) & (fv.astype(bool)) == fv.astype(bool)).all())
        sub = mol.HasSubstructMatch(piece)
        print(piece.GetNumHeavyAtoms(), "subset", ok, "substruct", sub)
        break
    break

smis = pd.read_parquet(W / "big_depth_population.parquet")
print(smis.shape)
