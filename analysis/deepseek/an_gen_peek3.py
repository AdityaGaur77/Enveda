"""AN_GEN probe 3: where do the 100 truth SMILES live?"""
import json
from pathlib import Path

import pandas as pd

root = Path(r'C:\Users\adity\Downloads\Enveda')
W = root / 'analysis/deepseek/work'

print('big_depth work files:')
for p in sorted(W.glob('big_depth*')):
    print(' ', p.name, p.stat().st_size)

pop = pd.read_parquet(W / 'big_depth_population.parquet')
keys = set(pop.key.astype(str))

pool = pd.read_parquet(root / 'ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet',
                       columns=['key', 'smiles'])
hit = pool[pool.key.astype(str).isin(keys)]
print('\npool rows matching bench keys:', len(hit), '/', len(keys), 'unique keys', hit.key.nunique())

from rdkit import Chem, RDLogger
from rdkit.Chem.MolStandardize import rdMolStandardize
RDLogger.DisableLog('rdApp.*')
te = rdMolStandardize.TautomerEnumerator()

san = dict(zip(pop.key.astype(str), pop.sanpier_key.astype(str)))
ok = bad = 0
smiles = {}
for r in hit.itertuples(index=False):
    k = str(r.key)
    if k in smiles:
        continue
    m = Chem.MolFromSmiles(str(r.smiles))
    if m is None:
        bad += 1
        continue
    Chem.RemoveStereochemistry(m)
    kk = Chem.MolToInchiKey(te.Canonicalize(m))[:14]
    if kk == san.get(k):
        smiles[k] = str(r.smiles)
        ok += 1
    else:
        bad += 1
print('canonical-key check vs sanpier_key: ok', ok, 'bad', bad, 'covered', len(smiles), '/', len(keys))
missing = keys - set(smiles)
print('missing keys:', sorted(missing)[:5])
