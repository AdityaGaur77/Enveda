import pandas as pd, numpy as np
W='analysis/deepseek/work/'
c=pd.read_parquet(W+'r5_pool_cands2_all.parquet', columns=['qk','skey','src'])
q=pd.read_parquet(W+'r5_queries2_all.parquet')
truth=dict(zip(q.key.astype(str), q.truth_skey.astype(str)))
c=c[c.qk.astype(str).isin(truth)]
c['truth']=c.skey.astype(str)==c.qk.astype(str).map(truth)
print('dtype truth', c.truth.dtype, 'sum', int(c.truth.sum()))
pc=c[c.src=='pubchem']
print('pc rows', len(pc), 'pc truth rows', int(pc.truth.sum()))
g=pc.groupby('qk').truth.max()
print('g dtype', g.dtype, 'g sum', g.sum(), 'len', len(g))
base=c.groupby('qk').truth.max()
print('base sum', base.sum(), 'len', len(base))
r=g.reindex(base.index)
print('reindexed dtype', r.dtype, 'nan', int(r.isna().sum()), 'sum', r.fillna(False).sum())
