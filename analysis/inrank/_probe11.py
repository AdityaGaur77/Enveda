"""Scratch probe 11: what identity does panel.parquet use, and why 380 vs 499 queries? Not a deliverable."""
import os
import pandas as pd
import pyarrow.parquet as pq
from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog('rdApp.*')

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TRAIN = os.path.join(ROOT, 'data', 'train.parquet')
PANEL = os.path.join(ROOT, 'ext', 'dmitriigluzdov__casmi26-natural-product-panel-benchmark', 'panel.parquet')

pan = pd.read_parquet(PANEL)
print('panel rows', len(pan), 'distinct molecule', pan.molecule.nunique())

q = pq.read_table(TRAIN, filters=[('ingest_lib', '=', 'enveda-np-examples')],
                  columns=['inchikey14', 'normalized_smiles', 'ionization_mode',
                           'adduct', 'ms2_mzs', 'ms2_normalized_intensities']).to_pandas()
print('train np rows', len(q), 'distinct raw ik14', q.inchikey14.nunique(),
      'distinct smiles', q.normalized_smiles.nunique())

taut = rdMolStandardize.TautomerEnumerator()
canon = {}
for s in q.normalized_smiles.unique():
    m = Chem.MolFromSmiles(s)
    canon[s] = Chem.MolToInchiKey(taut.Canonicalize(m))[:14] if m is not None else ''
q['ck'] = q.normalized_smiles.map(canon)
print('distinct canonical keys', q.ck.nunique())

raw = set(q.inchikey14)
cn = set(q.ck)
p = set(pan.molecule)
print('panel.molecule subset of raw      :', len(p & raw), '/', len(p))
print('panel.molecule subset of canonical:', len(p & cn), '/', len(p))

print()
print('rows per (ck, mode):', q.groupby(['ck', 'ionization_mode']).ngroups,
      '  rows per (raw, mode):', q.groupby(['inchikey14', 'ionization_mode']).ngroups)
print('raw keys with both polarities:', (q.groupby('inchikey14').ionization_mode.nunique() == 2).sum())
print('canonical keys with both polarities:', (q.groupby('ck').ionization_mode.nunique() == 2).sum())
print('modes present:', q.ionization_mode.value_counts().to_dict())
print('adducts present:', q.adduct.value_counts().head(8).to_dict())
