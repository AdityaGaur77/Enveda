import collections, math, re, statistics
import pandas as pd
import numpy as np

ROOT = r'C:\Users\adity\Downloads\Enveda'

src = open(f'{ROOT}/analysis/outside/r1208b_casmi26-e1-multispectrum-adjudication-541/cell_39.py', encoding='utf-8').read()
ns = {'math': math, 're': re, 'statistics': statistics}
exec(src[src.index('def _finite_number'):src.index('def e1_pool')], ns)
_condition = ns['_condition']

t = pd.read_parquet(f'{ROOT}/data/test.parquet',
                    columns=['molecule_id', 'spectrum_id', 'ionization_mode', 'adduct', 'collision_energy_ev'])
t['molecule_id'] = t.molecule_id.astype(str)
print('test.parquet rows:', len(t), 'molecules:', t.molecule_id.nunique())
print('spectra per molecule dist:', dict(sorted(collections.Counter(t.groupby('molecule_id').size().tolist()).items())))

rows = []
for mid, g in t.groupby('molecule_id', sort=False):
    conds = set()
    nvalid_spec = 0
    for r in g.to_dict('records'):
        c = _condition(r)
        if c is not None:
            conds.add(c)
            nvalid_spec += 1
    rows.append((mid, len(g), len(conds), nvalid_spec))
ng = [r[2] for r in rows]
print('valid E1 groups per molecule dist:', dict(sorted(collections.Counter(ng).items())))
print(f'molecules with >=2 valid groups: {sum(1 for x in ng if x >= 2)}/{len(rows)} '
      f'({100*sum(1 for x in ng if x >= 2)/len(rows):.1f}%)')
print(f'molecules with >=1 valid group: {sum(1 for x in ng if x >= 1)}/{len(rows)}')
# CE bin shapes
bins = collections.Counter()
for r in t.to_dict('records'):
    c = _condition(r)
    if c:
        bins[c[2]] += 1
print('CE-bin tuple freq (top 8):', bins.most_common(8))
# panel n_spectra for comparison
panel = pd.read_parquet(f'{ROOT}/ext/dmitriigluzdov__casmi26-natural-product-panel-benchmark/panel.parquet')
print('\npanel n_spectra dist:', collections.Counter(panel.n_spectra.tolist()))
