"""How many real-list molecules are FROZEN by kz's lambda sum = 1.0?

For each molecule, take ranks 1-25 of our own submission (the list the fusion cell edits), compute
molecular formulas, and look at the group that contains rank 1:
  - group size 2 (rank 1 plus exactly one other)  -> a swap needs lam(ice)+lam(gl) > 1, i.e. kz's 0.5/0.5 can NEVER move it
  - group size >= 3                              -> a reorder is possible even at sum 1.0
No truth is used: this is a property of the list, not a score.
"""
from collections import Counter
from pathlib import Path

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog("rdApp.*")
ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
FILES = [
    "work/out_v62-sim0_v1/submission.csv",
    "work/sub_casmi26-v54-check/submission.csv",
    "work/klogs/casmi26-nn480-v2np/submission.csv",
]


def formula(s):
    m = Chem.MolFromSmiles(s)
    return rdMolDescriptors.CalcMolFormula(m) if m is not None else "<bad>"


for rel in FILES:
    p = ROOT / rel
    if not p.exists():
        print(f"{rel}: missing")
        continue
    df = pd.read_csv(p, dtype=str, keep_default_na=False)
    col = "smiles" if "smiles" in df.columns else df.columns[-1]
    g1 = Counter()          # size of the group holding rank 1
    top2_same = 0
    top2_same_size2 = 0
    usable = 0
    for raw in df[col]:
        cands = [s for s in raw.replace(";", " ").split() if s][:25]
        if len(cands) < 2:
            continue
        usable += 1
        fms = [formula(s) for s in cands]
        cnt = Counter(fms)
        if fms[0] == fms[1]:
            top2_same += 1
            if cnt[fms[0]] == 2:
                top2_same_size2 += 1
        g1[cnt[fms[0]]] += 1
    print(f"{rel}: usable {usable}")
    print(f"  rank1 and rank2 share a formula: {top2_same} ({top2_same / max(usable, 1):.0%})")
    print(f"  ... and that group is exactly 2 members (frozen at lam sum 1.0): "
          f"{top2_same_size2} ({top2_same_size2 / max(usable, 1):.0%} of molecules)")
    print(f"  size of the group holding rank 1: {dict(sorted(g1.items()))}")
