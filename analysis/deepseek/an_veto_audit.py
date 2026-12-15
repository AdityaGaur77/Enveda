"""Which self-leak is real? (a) query as a *candidate* (legitimate: the library row is the
answer) vs (b) query as its own *anchor* (leak: hands the vote the query's own fingerprint).

Checks the neighbor parquets for anchors whose structure equals the query.
"""
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"
sys.path.insert(0, str(ROOT / "analysis/formulainj/_frozen/cells"))
from f47 import canonicalize_smiles_to_ik14

from rdkit import Chem, RDLogger
RDLogger.DisableLog("rdApp.*")


def canon(s):
    m = Chem.MolFromSmiles(str(s))
    return Chem.MolToSmiles(m) if m is not None else None


for nb in ("analog_var_neighbors_2ad.parquet", "an_cold_enveda_neighbors.parquet"):
    d = pd.read_parquet(W / nb)
    print("\n", nb, d.shape, list(d.columns))
    print(d.head(3).to_string())
    # population gives the query's own structure
    pop = pd.read_parquet(W / "big_depth_population.parquet")
    print("population cols", list(pop.columns)[:12])
