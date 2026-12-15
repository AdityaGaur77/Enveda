"""Leak audit of the analog neighbour lists.

For all 100 big_depth truths: Tanimoto(truth structure, each neighbour structure).
Any neighbour with T > 0.95 is a missed duplicate (group exclusion hole); a healthy list
has close-but-distinct analogs in the 0.4-0.9 band.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"
RDLogger.DisableLog("rdApp.*")
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def fp(s):
    m = Chem.MolFromSmiles(str(s))
    if m is None:
        return None
    Chem.RemoveStereochemistry(m)
    return gen.GetFingerprintAsNumPy(m).astype(bool)


tr = pd.read_parquet(ROOT / "data/train.parquet", columns=["inchikey14", "normalized_smiles"])
tsmi = {}
for k, s in zip(tr.inchikey14.astype(str).values, tr.normalized_smiles.astype(str).values):
    tsmi.setdefault(k, s)

nb = pd.read_parquet(W / "analog_neighbors.parquet")
rows = []
for key, g in nb.groupby("key"):
    t = fp(tsmi.get(str(key), ""))
    if t is None:
        continue
    for r in g.itertuples(index=False):
        a = fp(r.smiles)
        if a is None:
            continue
        inter = np.logical_and(t, a).sum()
        union = np.logical_or(t, a).sum()
        rows.append(dict(key=key, prank=r.prank, tan=inter / union if union else 0.0, modcos=r.modcos))

d = pd.DataFrame(rows)
print("pairs", len(d), "keys", d.key.nunique())
print("\nTanimoto(truth, neighbour) by rank:")
print(d.groupby("prank").tan.describe()[["count", "mean", "50%", "max"]].head(12).to_string())
print("\nneighbours with T>0.95:", int((d.tan > 0.95).sum()), "of", len(d),
      "| keys with any >0.95:", int(d[d.tan > 0.95].key.nunique()))
print("neighbours with T>0.85:", int((d.tan > 0.85).sum()))
print("\nbest neighbour T per key quantiles:", d.groupby("key").tan.max().quantile([.1, .25, .5, .75, .9]).round(3).to_dict())
print("top-1 neighbour T quantiles:", d[d.prank == 1].tan.quantile([.1, .25, .5, .75, .9]).round(3).to_dict())
print("\nmodcos of top-1 vs its Tanimoto (first 10):")
print(d[d.prank == 1].head(10).round(3).to_string(index=False))
