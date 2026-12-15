"""Scratch probe 6: same-formula negative availability + window composition. Not a deliverable."""
import os, time
from collections import Counter, defaultdict
import numpy as np, pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TRAIN = os.path.join(ROOT, 'data', 'train.parquet')
ALLOWED = ['pluskal_ms2', 'riken', 'gnps', 'massbank', 'mona', 'spectraverse', 'msdial', 'drug_plus', 'masaryk']

t0 = time.time()
df = pq.read_table(TRAIN, filters=[('ingest_lib', 'in', ALLOWED)],
                   columns=['ingest_lib', 'inchikey14', 'molecular_formula', 'normalized_smiles',
                            'precursor_mz', 'adduct', 'instrument_type']).to_pandas()
print('read %.1fs' % (time.time() - t0), 'rows', len(df), 'structures', df.inchikey14.nunique())

st = df.drop_duplicates('inchikey14')[['inchikey14', 'molecular_formula']]
vc = st.molecular_formula.value_counts()
print('formulas', len(vc))
print('structures per formula: p50 %d p75 %d p90 %d p95 %d p99 %d max %d' % tuple(
    vc.quantile([.5, .75, .9, .95, .99]).astype(int).tolist() + [vc.max()]))
print('share of structures in a formula with >=2 members: %.3f' % (vc[vc >= 2].sum() / vc.sum()))
print('share in formula with >=8 members: %.3f' % (vc[vc >= 8].sum() / vc.sum()))

# mass -> formula window composition
masses = {}
for f, smi in zip(st.molecular_formula, df.drop_duplicates('inchikey14').normalized_smiles):
    m = Chem.MolFromSmiles(smi)
    if m is None:
        continue
    masses[f] = rdMolDescriptors.CalcExactMolWt(m)
fm = pd.Series(masses)
order = np.argsort(fm.values)
fv = fm.values[order]; fk = fm.index.to_numpy()[order]

rng = np.random.default_rng(0)
pick = rng.choice(len(fk), 200, replace=False)
same = []; iso = []
for i in pick:
    m = fv[i]; tol = m * 10e-6
    lo, hi = np.searchsorted(fv, m - tol, 'left'), np.searchsorted(fv, m + tol, 'right')
    w = fk[lo:hi]
    f = fk[i]
    same.append(int((w == f).sum()))
    iso.append(int((w != f).sum()))
print('10 ppm window: median same-formula %d, median other-formula %d' % (np.median(same), np.median(iso)))
print('windows where same-formula count == 1 (truth alone): %.3f' % np.mean(np.array(same) == 1))
print('windows total size p50/p90 %d/%d' % (np.median(np.add(same, iso)), np.percentile(np.add(same, iso), 90)))
