"""Count how many of the 400 stand-in truths are ABSENT from the 710k public pool (the class-3 stratum).

An arm can only add value where the pipeline's own universe has the wrong structure. `in_pubchem == False` in the
55.9 M table marks exactly those. This sizes the stratum and the same-formula candidate set it implies, before any
scoring is spent on it.
"""
import io
import sys

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

import numpy as np
import pandas as pd
import pyarrow.dataset as ds
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors

RDLogger.DisableLog('rdApp.*')

DATA = r'C:\Users\adity\Downloads\Enveda\data'
POOL = r'C:\Users\adity\AppData\Local\Temp\opencode\np2\pool.parquet'
TRUTH = r'C:\Users\adity\Downloads\Enveda\work\validation_intel\visible_test_truth.parquet'

tr = pd.read_parquet(DATA + r'\train.parquet', columns=['inchikey14', 'normalized_smiles'])
t = pd.read_parquet(TRUTH)
t['ik'] = t.inchikey14.astype(str).str[:14]
g = t.groupby('molecule_id', sort=True)['ik'].agg(lambda s: sorted(set(s)))
g = g[g.map(len) == 1]
rows = t.drop_duplicates('molecule_id').set_index('molecule_id')['row'].to_dict()
smis, iks = {}, {}
for m, k in g.items():
    smis[m] = str(tr.iloc[int(rows[m])].normalized_smiles)
    iks[m] = k[0]
print(f'{len(g)} unambiguous molecules of {t.molecule_id.nunique()}')

f_of, mass_of = {}, {}
for m, s in smis.items():
    mol = Chem.MolFromSmiles(s)
    f_of[m] = rdMolDescriptors.CalcMolFormula(mol) if mol is not None else None
    mass_of[m] = rdMolDescriptors.CalcExactMolWt(mol) if mol is not None else None
forms = sorted({f for f in f_of.values() if f})
ms = np.array([v for v in mass_of.values() if v])
lo, hi = float(ms.min()) * (1 - 30e-6), float(ms.max()) * (1 + 30e-6)
d = ds.dataset(POOL, format='parquet').to_table(
    columns=['ik14', 'formula', 'mass', 'in_pubchem'], filter=(ds.field('formula').isin(forms))
    & (ds.field('mass') >= lo) & (ds.field('mass') <= hi)).to_pandas()
d['ik14'] = d['ik14'].astype(str).str[:14]
d['in_pubchem'] = (d['in_pubchem'] == True).astype(np.int8)
print(f'pool rows {len(d):,} | in_pubchem {int(d.in_pubchem.sum()):,}')

pool_of_formula = {f: gg for f, gg in d.groupby('formula', sort=False)}
novel, inpool, absent = [], [], []
for m in g.index:
    f = f_of[m]
    gg = pool_of_formula.get(f)
    if gg is None:
        absent.append(m)
        continue
    row = gg[gg.ik14 == iks[m]]
    if not len(row):
        absent.append(m)
        continue
    (inpool if int(row.in_pubchem.iloc[0]) else novel).append(m)
print(f'\ntruth in the 710k pool : {len(inpool)}')
print(f'truth NOT in the pool : {len(novel)}   <- class-3 stratum, wide pool is the only route')
print(f'truth absent from the wide pool too: {len(absent)} {absent[:5]}')
for m in novel:
    f = f_of[m]
    gg = pool_of_formula[f]
    w = gg[(gg.mass - mass_of[m]).abs() <= mass_of[m] * 10e-6]
    print(f'  {m} {iks[m]} {f:14} same-formula {len(w):5} | novel {int((w.in_pubchem == 0).sum()):5}'
          f' | in_pool {int((w.in_pubchem == 1).sum()):5}')
