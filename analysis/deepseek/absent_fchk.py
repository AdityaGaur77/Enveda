import pathlib

import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.rdMolDescriptors import CalcMolFormula

W = pathlib.Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
RDLogger.DisableLog("rdApp.*")
Rr = pd.read_parquet(W / "budget/sim_rank_rows.parquet")
T = pd.read_parquet(W / "budget/sim_truth.parquet")
forms = Rr.groupby(["mid", "shard"]).formula.agg(lambda v: set(v.dropna()))
n = miss = 0
bad = []
for r in T.to_dict("records"):
    m = Chem.MolFromSmiles(str(r["smiles"]))
    f = CalcMolFormula(m) if m is not None else None
    cf = forms.get((r["mid"], r["shard"]), set())
    n += 1
    if f not in cf:
        miss += 1
        bad.append((r["mid"], f, len(cf)))
print("truth formula present in candidates:", n - miss, "/", n)
print("missing:", bad)
