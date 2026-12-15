"""How much does Enveda's public Acanthaceae data add over our own pool?

Inputs:
  research/scrape/acanth/spectra_meta_props.parquet   (858 unique structures, k14 + mass + formula)
  ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet (our 710k pool)
  data/test.parquet                                    (400 test molecules)
Outputs:
  work/r12_ac_pool_overlap.json
"""
import json, pathlib, collections
import pandas as pd
import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[2]
AC = ROOT / 'research' / 'scrape' / 'acanth'
W = ROOT / 'analysis' / 'deepseek' / 'work'

props = pd.read_parquet(AC / 'spectra_meta_props.parquet')
props = props.drop_duplicates('k14').reset_index(drop=True)
print('acanth structures (unique k14):', len(props))

pm = pd.read_parquet(ROOT / 'ext' / 'ahmedberatozer__casmi26-v2-pool' / 'pool_meta.parquet')
print('pool cols:', list(pm.columns))
keycol = 'key'
pool_keys = set(pm[keycol].astype(str).str.upper())
print('pool rows', len(pm), 'unique keys', len(pool_keys), 'keycol', keycol)

ac_keys = set(props.k14.astype(str).str.upper())
inter = ac_keys & pool_keys
print(f'\nAcanthaceae structures already in our 710k pool: {len(inter)}/{len(ac_keys)} = {len(inter)/len(ac_keys):.3f}')
print('NEW structures not in pool:', len(ac_keys - pool_keys))

# also check raw (non-canonical) pool keys
for c in pm.columns:
    if 'key' in c.lower():
        print('  key-ish col', c, 'sample', str(pm[c].iloc[0])[:40])

out = {
    'acanth_unique_structures': int(len(ac_keys)),
    'in_pool': int(len(inter)),
    'new_to_pool': int(len(ac_keys - pool_keys)),
    'pool_rows': int(len(pm)),
    'pool_unique_keys': int(len(pool_keys)),
}
(W / 'r12_ac_pool_overlap.json').write_text(json.dumps(out, indent=2))
