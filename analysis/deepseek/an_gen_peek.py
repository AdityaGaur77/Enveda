"""AN_GEN probe 0: shapes of every input the generation arm needs (reuses an_gen_probe.py targets)."""
import json
from pathlib import Path

import pandas as pd

root = Path(r'C:\Users\adity\Downloads\Enveda')

p = root / 'work/graft/sublib.parquet'
print('SUBLIB exists', p.exists())
if p.exists():
    d = pd.read_parquet(p)
    print('sublib shape', d.shape, 'cols', d.columns.tolist())
    print(d.head(3).to_string())
    print('mass range', round(d.mass.min(), 3), round(d.mass.max(), 3),
          '| n>=3:', int((d.n >= 3).sum()), '| ctx:', sorted(d.ctx.unique().tolist()))

for name in ['analog_var_neighbors_2ad.parquet', 'an_cold_enveda_neighbors.parquet',
             'an_cold2_neighbors.parquet', 'analog_deployed_neighbors.parquet']:
    q = root / 'analysis/deepseek/work' / name
    if q.exists():
        d = pd.read_parquet(q)
        g = d.groupby('key').size()
        print(name, d.shape, '| queries', d.key.nunique(),
              '| anchors/query median', float(g.median()), 'max', int(g.max()),
              '| modcos p10/p50', round(d.modcos.quantile(.1), 3), round(d.modcos.quantile(.5), 3))

b = json.load(open(root / 'work/isobench/bench.json'))
x = b[0]
print('\nisobench n', len(b), '| spectra type', type(x['spectra']))
s0 = x['spectra'][0] if isinstance(x['spectra'], list) else x['spectra']
print('spectra[0]:', str(s0)[:400])
print('libs:', pd.Series([e['lib'] for e in b]).value_counts().to_dict())

miss = root / 'work/class3/misses.csv'
print('\nclass3 misses.csv exists', miss.exists())
if miss.exists():
    m = pd.read_csv(miss)
    print('misses shape', m.shape, 'cols', m.columns.tolist())
    print(m.head(3).to_string())

pop = pd.read_parquet(root / 'analysis/deepseek/work/big_depth_population.parquet')
print('\nbig_depth population', pop.shape, 'cols', pop.columns.tolist())
