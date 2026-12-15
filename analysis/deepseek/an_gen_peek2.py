"""AN_GEN probe 2: bench fields (truth smiles), panel-product truth keys, warm parquet order."""
import json
from pathlib import Path

import pandas as pd

root = Path(r'C:\Users\adity\Downloads\Enveda')
W = root / 'analysis/deepseek/work'

b = json.load(open(W / 'big_depth_bench.json'))
print('big_depth_bench type', type(b))
if isinstance(b, dict):
    print('keys', list(b.keys())[:10])
    rows = b.get('rows') or b.get('records') or []
else:
    rows = b
print('n rows', len(rows))
if rows:
    r0 = rows[0]
    print('row keys', list(r0.keys()))
    print({k: r0[k] for k in r0 if not isinstance(r0[k], (list, dict))})

nb = pd.read_parquet(W / 'analog_var_neighbors_2ad.parquet')
print('\nwarm parquet sorted by (key, prank)?',
      nb.equals(nb.sort_values(['key', 'prank']).reset_index(drop=True)))
print('prank range', nb.prank.min(), nb.prank.max())
g = nb.groupby('key').prank.apply(lambda s: sorted(s) == list(range(1, len(s) + 1)))
print('all queries have contiguous 1..k pranks:', bool(g.all()))
