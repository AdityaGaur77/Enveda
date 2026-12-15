"""Identity audit, sharper than the Tanimoto audit.

A Tanimoto of 0.85-0.95 between truth and neighbour can be either a close analogue (fine) or
the same compound recorded under a different InChIKey-14 / tautomer (a group-exclusion hole, i.e.
a leak).  Tanimoto cannot tell them apart, so compare constitution directly:

  * stereo-stripped canonical SMILES equality  -> identical constitution, leak
  * standard InChI (mobile-H normalised) equality -> identical constitution incl. tautomers, leak
  * molecular formula                          -> annotate the high-Tanimoto pairs

Also recompute the best-neighbour Tanimoto restricted to neighbours that are NOT the same
constitution.
"""
import numpy as np
import pandas as pd
from pathlib import Path
from rdkit import Chem, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"
RDLogger.DisableLog("rdApp.*")
gen = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
TE = rdMolStandardize.TautomerEnumerator()


def prep(s):
    m = Chem.MolFromSmiles(str(s))
    if m is None:
        return None
    m = Chem.RemoveHs(m)
    Chem.RemoveStereochemistry(m)
    return m


def fp(m):
    return gen.GetFingerprintAsNumPy(m).astype(bool)


def canon(m):
    return Chem.MolToSmiles(m, canonical=True, isomericSmiles=False)


def inchi1(m):
    try:
        return Chem.MolToInchi(m, options="/SNon")
    except Exception:
        return None


tr = pd.read_parquet(ROOT / "data/train.parquet", columns=["inchikey14", "normalized_smiles"])
tsmi = {}
for k, s in zip(tr.inchikey14.astype(str).values, tr.normalized_smiles.astype(str).values):
    tsmi.setdefault(k, s)

nb = pd.read_parquet(W / "analog_neighbors.parquet")
rows = []
cache = {}
for key, g in nb.groupby("key"):
    tm = prep(tsmi.get(str(key), ""))
    if tm is None:
        continue
    tc, ti, tf = canon(tm), inchi1(tm), rdMolDescriptors.CalcMolFormula(tm)
    t_fp = fp(tm)
    for r in g.itertuples(index=False):
        am = prep(r.smiles)
        if am is None:
            continue
        ac = canon(am)
        inter = np.logical_and(t_fp, fp(am)).sum()
        union = np.logical_or(t_fp, fp(am)).sum()
        rows.append(dict(key=key, prank=int(r.prank), modcos=float(r.modcos),
                         tan=float(inter / union) if union else 0.0,
                         same_canon=bool(ac == tc),
                         same_inchi=(inchi1(am) == ti) if ti else False,
                         same_formula=bool(rdMolDescriptors.CalcMolFormula(am) == tf)))

d = pd.DataFrame(rows)
print("pairs", len(d), "keys", d.key.nunique())
print("same constitution (canonical SMILES):", int(d.same_canon.sum()))
print("same constitution (standard InChI):  ", int(d.same_inchi.sum()))
print("either:                             ", int((d.same_canon | d.same_inchi).sum()))
d["identical"] = d.same_canon | d.same_inchi
print("\nkeys with any identical neighbour:", d[d.identical].key.nunique(), "of", d.key.nunique())
if d.identical.any():
    print(d[d.identical].sort_values("tan", ascending=False).head(20).round(3).to_string(index=False))

print("\nhigh-Tanimoto pairs (>=0.70): identity breakdown")
hi = d[d.tan >= 0.70]
print("  n", len(hi), "keys", hi.key.nunique(), "| identical", int(hi.identical.sum()),
      "| same formula", int(hi.same_formula.sum()))
print(hi.sort_values("tan", ascending=False).head(15).round(3).to_string(index=False))

print("\nTanimoto distribution")
print(d.tan.quantile([.5, .75, .9, .95, .99, 1.0]).round(3).to_dict())

# best neighbour Tanimoto once identical neighbours are dropped
clean = d[~d.identical]
best = clean.groupby("key").tan.max()
print("\nbest DISTINCT-neighbour Tanimoto per key:",
      best.quantile([.1, .25, .5, .75, .9]).round(3).to_dict())
print("keys with best distinct T >= 0.7:", int((best >= 0.7).sum()),
      "| >= 0.6:", int((best >= 0.6).sum()), "| >= 0.5:", int((best >= 0.5).sum()))
d.to_parquet(W / "analog_identity.parquet", index=False)
