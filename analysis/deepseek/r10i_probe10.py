import pandas as pd, numpy as np
W='analysis/deepseek/work/'
c=pd.read_parquet(W+'r5_pool_cands2_all.parquet', columns=['qk','skey','src'])
q=pd.read_parquet(W+'r5_queries2_all.parquet')
truth=dict(zip(q.key.astype(str), q.truth_skey.astype(str)))
c['truth']=c.skey.astype(str)==c.qk.astype(str).map(truth).fillna('__none__')
print('qk sample', list(c.qk.unique()[:5]), 'n', c.qk.nunique())
print('q key sample', list(q.key.astype(str)[:5]), 'n', len(q))
print('truth rows by src'); print(c[c.truth].src.value_counts().to_string())
pc=c[c.src=='pubchem']
print('pubchem truth rows', int(pc.truth.sum()), 'on queries', pc[pc.truth].qk.nunique())
print('overall truth present queries', c.groupby('qk').truth.max().sum())
print('truth present but no pubchem truth row:',
      int((c.groupby('qk').truth.max() & ~c.groupby('qk').apply(lambda g: g[g.truth].src.eq('pubchem').any())).sum()))
t=pd.read_parquet(W+'r5_pool_cands_tims.parquet', columns=['qk','ck','src'])
print('\ntims qk n', t.qk.nunique(), list(t.qk.unique()[:5]))
print('tims qk in r5 queries:', int(pd.Series(t.qk.unique()).isin(q.key.astype(str)).sum()))
import glob
for f in glob.glob(W+'*queries*.parquet')+glob.glob(W+'*tims*.parquet')+glob.glob(W+'*clean*.parquet'):
    print(' file', f.split('\\')[-1])
