"""Scratch probe 7: candidate pool sizes, panel coverage in LOTUS, window composition. Not a deliverable."""
import os
import numpy as np, pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem
from rdkit.Chem import rdMolDescriptors

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TRAIN = os.path.join(ROOT, 'data', 'train.parquet')
PANEL = os.path.join(ROOT, 'ext', 'dmitriigluzdov__casmi26-natural-product-panel-benchmark', 'panel.parquet')
LOTUS = os.path.join(os.environ['LOCALAPPDATA'], 'Temp', 'opencode', 'ds_lotus', 'natural_products.parquet')

lot = pd.read_parquet(LOTUS)
print('lotus', len(lot), list(lot.columns))
print(lot.head(2).to_string())

tr = pq.read_table(TRAIN, columns=['ingest_lib', 'inchikey14', 'molecular_formula', 'normalized_smiles']).to_pandas()
st = tr.drop_duplicates('inchikey14')
print('train unique structures', len(st))

pan = pd.read_parquet(PANEL)
pr = pan[['molecule', 'measured_neutral_mass', 'true_mass']]
print('panel', len(pr), 'in lotus', pr.molecule.isin(set(lot.ik14)).sum())

# exact masses
def masses_for(smiles):
    out = np.full(len(smiles), np.nan, np.float32)
    for i, s in enumerate(smiles):
        m = Chem.MolFromSmiles(s) if isinstance(s, str) else None
        if m is not None:
            out[i] = rdMolDescriptors.CalcExactMolWt(m)
    return out

st = st.assign(exact_mass=masses_for(st.normalized_smiles.values))
lot2 = lot.assign(exact_mass=masses_for(lot.smiles.values))[['ik14', 'smiles', 'exact_mass']].dropna()
st2 = st[['inchikey14', 'ingest_lib', 'exact_mass']].dropna()
pool = pd.concat([st2.rename(columns={'inchikey14': 'key'}), lot2.rename(columns={'ik14': 'key'})[['key', 'exact_mass']]])
pool = pool.drop_duplicates('key').sort_values('exact_mass').reset_index(drop=True)
print('pool structures', len(pool))

mv = pool.exact_mass.values
sizes = []
same = []
for m in pr.measured_neutral_mass.values:
    tol = m * 10e-6
    lo, hi = np.searchsorted(mv, m - tol, 'left'), np.searchsorted(mv, m + tol, 'right')
    sizes.append(hi - lo)
sizes = np.array(sizes)
print('panel 10 ppm window over pool: p10 %d p50 %d p90 %d max %d' % (
    np.percentile(sizes, 10), np.median(sizes), np.percentile(sizes, 90), sizes.max()))

# how many panel truths are reachable at all
locked = np.isin(pr.molecule.values, set(pool.key))
print('panel truth present in pool: %d/250' % locked.sum())
