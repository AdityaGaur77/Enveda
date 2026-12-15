"""Assert per-molecule: valid E1 groups == usable spectra (singleton groups) on test.parquet."""
import math, re, statistics, collections
import pandas as pd

ROOT = r'C:\Users\adity\Downloads\Enveda'
src = open(f'{ROOT}/analysis/outside/r1208b_casmi26-e1-multispectrum-adjudication-541/cell_39.py', encoding='utf-8').read()
ns = {'math': math, 're': re, 'statistics': statistics}
exec(src[src.index('def _finite_number'):src.index('def e1_pool')], ns)

t = pd.read_parquet(f'{ROOT}/data/test.parquet',
                    columns=['molecule_id', 'spectrum_id', 'ionization_mode', 'adduct', 'collision_energy_ev'])
t['molecule_id'] = t.molecule_id.astype(str)
bad = 0
multi = []
for mid, g in t.groupby('molecule_id', sort=False):
    cc = collections.Counter(ns['_condition'](r) for r in g.to_dict('records'))
    cc.pop(None, None)
    if any(v > 1 for v in cc.values()):
        multi.append((mid, dict(cc)))
    if sum(cc.values()) + sum(1 for r in g.to_dict('records') if ns['_condition'](r) is None) != len(g):
        bad += 1
print('molecules with any multi-spectrum group:', len(multi))
print('accounting mismatches:', bad)
for mid, cc in multi[:5]:
    print(mid, {str(k): v for k, v in cc.items() if v > 1})
