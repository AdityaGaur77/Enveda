"""Final leak audit for the analog bench.

1. truth canonical key (stereo-stripped, tautomer-canonical) vs the sanpier key used for exclusion;
2. max Tanimoto between the truth structure and any retained neighbour (should be < 1: no copy of
   the truth survives the group exclusion);
3. how many tier candidates are exactly a retained neighbour structure (that is the intended
   signal, not a leak: the candidate is PubChem's structure, the neighbour is a train spectrum).
"""
import json
from pathlib import Path

import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator

RDLogger.DisableLog("rdApp.*")
ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"
GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)


def fp(s):
    m = Chem.MolFromSmiles(str(s))
    if m is None:
        return None
    Chem.RemoveStereochemistry(m)
    return GEN.GetFingerprintAsNumPy(m).astype(bool)


def skey(s, cache={}):
    if s in cache:
        return cache[s]
    from rdkit.Chem.MolStandardize import rdMolStandardize
    try:
        m = Chem.MolFromSmiles(str(s))
        Chem.RemoveStereochemistry(m)
        m = rdMolStandardize.TautomerEnumerator().Canonicalize(m)
        v = Chem.MolToInchiKey(m)[:14]
    except Exception:
        v = ""
    cache[s] = v
    return v


pop = pd.read_parquet(W / "big_depth_population.parquet")
nb = pd.read_parquet(W / "analog_neighbors.parquet")
tr = pd.read_parquet(ROOT / "data/train.parquet", columns=["inchikey14", "normalized_smiles"])
tm = {}
for k, s in zip(tr.inchikey14.astype(str), tr.normalized_smiles.astype(str)):
    tm.setdefault(k, s)

same = 0
bad = []
for r in pop.itertuples(index=False):
    k = str(r.key)
    s = tm.get(k)
    if s is None:
        bad.append((k, "no truth smiles"))
        continue
    ck = skey(s)
    if ck == str(r.sanpier_key):
        same += 1
    else:
        bad.append((k, f"canon {ck} vs sanpier {r.sanpier_key}"))
print("canonical truth key == sanpier key:", same, "/", len(pop))
for b in bad[:8]:
    print("  ", b)

mx = []
for k, g in nb.groupby("key"):
    t = fp(tm[str(k)]) if str(k) in tm else None
    if t is None:
        continue
    best = 0.0
    for s in g.smiles.astype(str).unique():
        a = fp(s)
        if a is None:
            continue
        u = np.logical_or(t, a).sum()
        if u:
            best = max(best, np.logical_and(t, a).sum() / u)
    mx.append(best)
mx = np.array(mx)
print("max truth-vs-neighbour Tanimoto:", np.round(np.quantile(mx, [0, .25, .5, .75, .9, 1]), 3).tolist())
print("molecules with a Tanimoto-1.0 neighbour (leak if >0):", int((mx >= 0.999999).sum()))
print("molecules with a Tanimoto>=0.95 neighbour:", int((mx >= 0.95).sum()))
