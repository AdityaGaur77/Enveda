"""Second leak check: is any library neighbour the query's truth under a different InChIKey-14?

The exclusion in an_main_prep removes the query's own key, but a train row for the same structure under a
different key (stereo/tautomer variant, or a different salt) would still be a near-identity neighbour.
Tanimoto(truth, neighbour_structure) = 1 flags exactly that."""
import json
from pathlib import Path

import numpy as np
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")
ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
OUT = ROOT / "analysis/deepseek/work/anmain"
SIM = ROOT / "work"
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def fp(smi):
    try:
        m = Chem.MolFromSmiles(smi)
        return gen.GetFingerprint(m) if m is not None else None
    except Exception:
        return None


truth_smiles = {}
for k in range(6):
    t = __import__("pandas").read_csv(SIM / f"out_v66-sim{k}" / "sim_truth.csv")
    for r in t.itertuples(index=False):
        truth_smiles[str(r.mid)] = str(r.smiles)

worst = []
for k in (0, 1, 2):
    prep = json.loads((OUT / f"sim{k}_prep.json").read_text(encoding="utf-8"))
    for mid, edges in prep["lib_edges"].items():
        ts = truth_smiles.get(mid, "")
        f = fp(ts)
        if f is None:
            continue
        best = 0.0
        for ik, cos, *_ in edges:
            g = fp(prep["structures"].get(ik, ""))
            if g is None:
                continue
            best = max(best, DataStructs.TanimotoSimilarity(f, g))
        worst.append((best, k, mid))
worst.sort(reverse=True)
arr = np.array([w[0] for w in worst])
print("queries checked", len(arr))
print("max Tanimoto(truth, any kept neighbour):", round(float(arr.max()), 4))
print("quantiles:", {q: round(float(np.quantile(arr, q)), 3) for q in (.5, .9, .99, 1)})
print("count == 1.0:", int((arr >= 0.999).sum()), " >=0.95:", int((arr >= 0.95).sum()))
print("top 10:", [(round(s, 4), k, m) for s, k, m in worst[:10]])
