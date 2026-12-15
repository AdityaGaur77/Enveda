"""AN_DEAD: list entries whose monoisotopic mass misses every spectrum's neutral mass (given adduct) by > tol ppm.
Such an entry cannot be the truth (if the adduct label is right). usage: python an_dead.py <submission.csv> [tol_ppm]"""
import sys, collections, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem.Descriptors import ExactMolWt
RDLogger.DisableLog('rdApp.*')
E = 0.000548579909; H = 1.007825032 - E
SH = {'[M+H]+': H, '[M-H]-': -H, '[M+CH2O2-H]-': 46.005479 - H, '[M+Na]+': 22.989769 - E, '[M+NH4]+': 18.034374 - E,
      '[M+K]+': 38.963707 - E, '[M+Cl]-': 34.968853 + E}
tol = float(sys.argv[2]) if len(sys.argv) > 2 else 20
t = pd.read_parquet('data/test.parquet')
neu = collections.defaultdict(list)
for r in t.itertuples():
    if r.adduct in SH: neu[r.molecule_id].append(r.precursor_mz - SH[r.adduct])
d = pd.read_csv(sys.argv[1], dtype=str, keep_default_na=False)
n = dead = 0; pos = collections.Counter(); worst = []
for mid, x in zip(d.molecule_id, d.smiles):
    L = [s for s in x.split(';') if s]
    if len(L) < 20 or not neu[mid]: continue
    for i, s in enumerate(L[:25]):
        m = Chem.MolFromSmiles(s)
        if m is None: continue
        w = ExactMolWt(m); e = min(abs(w - nm) / nm * 1e6 for nm in neu[mid]); n += 1
        if e > tol:
            dead += 1; pos[i + 1] += 1
            if len(worst) < 8: worst.append((mid, i + 1, round(e), round(w, 4), [round(v, 4) for v in neu[mid]][:2]))
print(f'entries {n} dead(>{tol} ppm) {dead} by rank {dict(sorted(pos.items()))}'); print(worst)
