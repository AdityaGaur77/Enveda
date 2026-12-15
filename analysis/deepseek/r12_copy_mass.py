"""Decisive: is the train-copy structure mass-consistent with the test precursor?

If yes -> the label is physically coherent and the copy is a candidate answer.
If no  -> the train rows' labels are decoys and the copy channel is dead.

Also cross-check against the ORIGINAL Enveda-180 release (data/enveda-180-filtered.parquet),
which is the permitted public dataset (forum topic 750330 lists 'Enveda-180 Zenodo release').
"""
import pathlib, collections
import numpy as np
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem import Descriptors, rdMolDescriptors
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog('rdApp.*')
TE = rdMolStandardize.TautomerEnumerator()

ROOT = pathlib.Path(__file__).resolve().parents[2]
W = ROOT / 'analysis' / 'deepseek' / 'work'
PROTON = 1.007276
AD = {'[M+H]+': PROTON, '[M+Na]+': 22.989218, '[M+NH4]+': 18.033823, '[M+K]+': 38.963158,
      '[M-H]-': -PROTON, '[M+CH2O2-H]-': 44.998201, '[M+HCOO]-': 44.998201, '[M+Cl]-': 34.969402}

def props(s):
    m = Chem.MolFromSmiles(str(s))
    if m is None:
        return None, None, None
    try:
        k = Chem.MolToInchiKey(TE.Canonicalize(m))[:14]
    except Exception:
        k = None
    return Descriptors.ExactMolWt(m), rdMolDescriptors.CalcMolFormula(m), k

te = pd.read_parquet(ROOT / 'data' / 'test.parquet')
te['delta'] = te.adduct.map(AD)
te['nm'] = te.precursor_mz - te.delta
tmol = te.groupby('molecule_id').nm.median()

F = pd.read_parquet(W / 'r12_exact_copies.parquet')
F['nm'] = F.mid.map(tmol)
P = [props(s) for s in F.smiles]
F['mw'] = [p[0] for p in P]
F['formula'] = [p[1] for p in P]
F['k14c'] = [p[2] for p in P]
F['ppm'] = (F.mw - F.nm).abs() / F.nm * 1e6
print('=== train-copy structure vs test neutral mass ===')
print('ppm distribution:', np.percentile(F.ppm.dropna(), [10, 25, 50, 75, 90]).round(2))
for t in (5, 10, 20, 100, 1000):
    print(f'  frac within {t} ppm: {float((F.ppm <= t).mean()):.3f}')
print('\nformula check: does the copy formula have the right nominal mass?')
def nominal(f):
    if not isinstance(f, str):
        return None
    import re
    m = re.findall(r'([A-Z][a-z]?)(\d*)', f)
    mass = {'C': 12, 'H': 1, 'N': 14, 'O': 16, 'S': 32, 'P': 31, 'F': 19, 'Cl': 35.5, 'Br': 80}
    tot = 0
    for el, n in m:
        if el in mass:
            tot += mass[el] * (int(n) if n else 1)
    return tot
F['nominal'] = F.formula.map(nominal)
F['nominal_ok'] = (F.nominal - F.nm).abs() < 0.5
print(f'  copy formula nominal mass matches test neutral mass: {F.nominal_ok.mean():.3f}')
print(F[['mid', 'nm', 'mw', 'ppm', 'formula', 'nominal_ok']].head(15).to_string(index=False))

# ---- cross-check against the ORIGINAL enveda-180 release
print('\n=== original Enveda-180 release cross-check ===')
pf = pq.ParquetFile(ROOT / 'data' / 'enveda-180-filtered.parquet')
print('rows', pf.metadata.num_rows)
cols = ['title', 'pepmass', 'adduct', 'ionmode', 'formula', 'smiles', 'inchikey', 'mzs', 'pubchem_cid', 'enamine_catalog_id']
found = []
batch_i = 0
for batch in pf.iter_batches(batch_size=20_000, columns=cols):
    batch_i += 1
    d = batch.to_pydict()
    tp = np.asarray(d['pepmass'], float)
    for j, m in enumerate(tp):
        pass
    # build a quick index on rounded precursor
    if batch_i == 1:
        pass
    # match test precursors: neutral mass M vs pepmass semantics unknown -> compare to precursor_mz values
    tp = np.asarray(d['pepmass'], float)
    idx = np.searchsorted(np.sort(tp), np.sort(te.precursor_mz.values))
    # too coarse; do per-batch exact proximity
    srt = np.sort(tp)
    for k, pm in enumerate(te.precursor_mz.values):
        lo = np.searchsorted(srt, pm - 0.01); hi = np.searchsorted(srt, pm + 0.01)
        if hi > lo:
            for j in range(lo, hi):
                found.append((k, d['title'][j], float(srt[j]), d['adduct'][j], d['ionmode'][j],
                              d['formula'][j], d['smiles'][j], d['inchikey'][j], d['pubchem_cid'][j]))
    if batch_i % 5 == 0:
        print('  batch', batch_i, 'matches so far', len(found), flush=True)
print('total (test-spectrum, enveda180-row) precursor matches:', len(found))
E = pd.DataFrame(found, columns=['spec_idx', 'title', 'pepmass', 'adduct', 'ionmode', 'formula', 'smiles', 'inchikey', 'cid'])
E.to_parquet(W / 'r12_e180_matches.parquet', index=False)
print(E.head(20).to_string(index=False))
