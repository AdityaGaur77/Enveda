"""Local-only environment probe for AN-NP; writes nothing."""
import os
import sys
import time

from rdkit import Chem, RDLogger, __version__
from rdkit.Chem import RDConfig

RDLogger.DisableLog("rdApp.*")
print("python", sys.version)
print("rdkit", __version__)
sys.path.append(os.path.join(RDConfig.RDContribDir, "NP_Score"))
import npscorer

t0 = time.time()
model = npscorer.readNPModel()
print("np_model", os.path.join(RDConfig.RDContribDir, "NP_Score"), "load_s", round(time.time() - t0, 3))
for smi in ("CCO", "c1ccccc1", "O=C1CC(C2=CC=CC=C2)OC3=CC=CC=C13", "CC(C)(C)C(=O)Cl"):
    mol = Chem.MolFromSmiles(smi)
    t0 = time.time()
    score = float(npscorer.scoreMol(mol, model))
    print(smi, score, "score_s", round(time.time() - t0, 6))
