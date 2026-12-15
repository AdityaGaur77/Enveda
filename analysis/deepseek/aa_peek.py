import json
import sys
from pathlib import Path

import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')
W = Path(r'C:/Users/adity/Downloads/Enveda/analysis/deepseek/work')
pop = pd.read_parquet(W / 'big_depth_population.parquet')
print('pop cols:', list(pop.columns), len(pop))
nb = pd.read_parquet(W / 'analog_neighbors.parquet')
print('nb cols:', list(nb.columns), len(nb), 'queries', nb.key.nunique())
bj = json.load(open(W / 'analog_bench.json'))
r0 = bj['rows'][0]
print('bench rows:', len(bj['rows']), 'rank cols:', sorted(k for k in r0 if k.startswith('rank')))
print('rank_amax mrr5:', sum(0.5 for x in bj['rows'] if x.get('rank_amax') == 1) / len(bj['rows']))
