"""big_posiso step 3: a minimal RDKit positional-isomer enumerator.

For a candidate structure, move each exocyclic single-bond substituent to every other ring atom of the
same ring (that has a hydrogen). Products that are valid, same-formula and not already in the list are
new decoys. Measure, on the truth-deleted leak-free hardbench lists:
  * reach      : is the truth among the new isomers of the rank-1 / top-3 members?
  * decoy load : how many new isomers per molecule does that cost?
Leak-free (sanpier validation split NP + timsTOF); the truth is used only to score reach.
"""
import os, json, sys, time
import numpy as np
import pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors
RDLogger.DisableLog('rdApp.*')
ROOT = r'C:\Users\adity\Downloads\Enveda'
HB = os.path.join(ROOT, 'work', 'hardbench')
OUT = os.path.join(ROOT, 'analysis', 'deepseek', 'work')
B = pd.read_parquet(os.path.join(HB, 'bench_hard.parquet'))

def z(v):
    v = np.asarray(v, float); ok = np.isfinite(v)
    if ok.sum() < 2: return np.zeros_like(v)
    sd = v[ok].std(ddof=1)
    o = (v - v[ok].mean()) / sd if sd > 0 else np.zeros_like(v)
    o[~ok] = 0.0
    return o

def canon(smi):
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if m is None:
        return None, None
    Chem.RemoveStereochemistry(m)
    return m, Chem.MolToSmiles(m)

def move_isomers(smi, cap_moves=400):
    """All single-substituent relocation products (canonical SMILES, no stereo)."""
    m = Chem.MolFromSmiles(smi) if isinstance(smi, str) else None
    if m is None:
        return set()
    Chem.RemoveStereochemistry(m)
    ri = m.GetRingInfo()
    out = set()
    nat = m.GetNumAtoms()
    for ring in ri.AtomRings():
        rset = set(ring)
        for r in ring:
            a = m.GetAtomWithIdx(r)
            for b in a.GetBonds():
                o = b.GetOtherAtomIdx(r)
                if o in rset or b.GetBondType() != Chem.BondType.SINGLE:
                    continue
                # exocyclic single bond r->o ; move the whole branch to another ring atom
                for r2 in ring:
                    if r2 == r:
                        continue
                    a2 = m.GetAtomWithIdx(r2)
                    if a2.GetTotalNumHs() < 1:
                        continue
                    try:
                        rw = Chem.RWMol(m)
                        rw.RemoveBond(r, o)
                        rw.AddBond(r2, o, Chem.BondType.SINGLE)
                        nm = rw.GetMol()
                        Chem.SanitizeMol(nm)
                        Chem.RemoveStereochemistry(nm)
                        sm = Chem.MolToSmiles(nm)
                        if Chem.MolToSmiles(nm, canonical=False) != Chem.MolToSmiles(m, canonical=False):
                            out.add(sm)
                    except Exception:
                        continue
                    if len(out) > cap_moves:
                        return out
    return out

if __name__ == '__main__':
    print('smoke')
    for s in ['COc1ccc(C)cc1', 'OC1CCCCC1', 'COc1cc2ccccc2cc1O']:
        iso = move_isomers(s)
        print(s, '->', len(iso), sorted(iso)[:6])
