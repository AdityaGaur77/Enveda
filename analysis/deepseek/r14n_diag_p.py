import numpy as np, pandas as pd, pickle
from pathlib import Path
W = Path(__file__).resolve().parents[2]/'analysis/deepseek/work'
c = pd.read_parquet(W/'r14n_npx_cache.parquet')
print('all', len(c), 'p quantiles', np.nanquantile(c.p_np,[0,.01,.1,.25,.5,.75,.9,.99,1]).round(5))
print('in_table', c.in_table.mean().round(3))
# by bench membership
import r14n_npx_price as P
for name, rows in P.load_benches().items():
    smi = {s for _,ss,_ in rows for s in ss}
    d = c[c.smiles.isin(smi)]
    print(name, 'n',len(d), 'p q', np.nanquantile(d.p_np,[.1,.5,.9]).round(5), 'in_table',d.in_table.mean().round(3))
# tims specifics: query smiles
q = pd.read_parquet(W/'r8_tims_queries.parquet')
qq = c[c.smiles.isin(set(q.smiles))]
print('tims query self', len(qq), 'p', np.nanquantile(qq.p_np,[.1,.5,.9]).round(6), 'in_table', qq.in_table.mean())
sc = pickle.load(open(W/'r8_tims_scores_300.pkl','rb'))
r = sc['rows'][0]
print('first query', r['qk'], 'keys0-5', r['keys'][:5])
d = c[c.smiles.isin(set(r['smiles'][:25]))]
print('first list p', np.round(d.p_np.values,6)[:10], 'in_table', d.in_table.values[:10])
print('truth in list?', r['qk'] in r['keys'][:25], 'pos', r['keys'][:25].index(r['qk']) if r['qk'] in r['keys'][:25] else None)
# pool src of tims candidates
pm = pd.read_parquet(Path(__file__).resolve().parents[2]/'ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet')
sub = pm[pm.key.isin(r['keys'][:25])]
print('tims first-list pool src', sub.src.value_counts().to_dict())
