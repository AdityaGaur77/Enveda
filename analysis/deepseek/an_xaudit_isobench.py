"""AN-XAUDIT: are the isobench truths train.parquet structures? (engine-1 leak check)"""
import json
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import inchi

RDLogger.DisableLog("rdApp.*")
ROOT = Path(r"C:\Users\adity\Downloads\Enveda")

ts = pd.read_parquet(ROOT / "work/cache/train_structs.parquet", columns=["inchikey14"])
ik = set(ts.inchikey14)


def ik14(s):
    m = Chem.MolFromSmiles(str(s))
    if m is None:
        return None
    i = inchi.MolToInchi(m)
    k = inchi.InchiToInchiKey(i) if i else None
    return k[:14] if k else None


d = json.loads((ROOT / "work/isobench/bench.json").read_text(encoding="utf-8"))
mols = d["mols"] if isinstance(d, dict) and "mols" in d else (d if isinstance(d, list) else d.get("molecules", []))
print("isobench mols:", len(mols), "| keys of first:", list(mols[0].keys()) if mols else None)
hits = 0
n = 0
for m in mols:
    s = m.get("truth") or m.get("truth_smiles") or m.get("smiles")
    if not s:
        continue
    n += 1
    k = ik14(s)
    hits += int(k in ik if k else False)
print(f"isobench truths in train_structs: {hits}/{n}")
