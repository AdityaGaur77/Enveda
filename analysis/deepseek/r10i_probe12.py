import pandas as pd, numpy as np
W='analysis/deepseek/work/'
pm=pd.read_parquet('ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet')
print('pool_meta', pm.shape, list(pm.columns))
print(pm.head(2).to_string()[:600])
c=pd.read_parquet(W+'r5_pool_cands2_all.parquet', columns=['qk','skey','src'])
q=pd.read_parquet(W+'r5_queries2_all.parquet')
truth=dict(zip(q.key.astype(str), q.truth_skey.astype(str)))
c['truth']=c.skey.astype(str)==c.qk.astype(str).map(truth).fillna('__x__')
alt=c[c.truth & (c.src!='pubchem')]
print('\nnon-tier truth rows:', len(alt)); print(alt.to_string())
keys=set(pm.key.astype(str)) if 'key' in pm.columns else set()
print('\nof those, key present in pool_meta:', sum(k in keys for k in alt.skey.astype(str)))
sub=pm[pm.key.astype(str).isin(set(alt.skey.astype(str)))]
print(sub[['key','formula','mass','src']].to_string() if len(sub) else 'none')
# is that formula present in the pubchem tier at all?
m=np.load('ext/ahmedberatozer__casmi26-pubchem-tier/pc_mass.npy', mmap_mode='r')
for _, r in sub.iterrows():
    M=float(r['mass']); lo=int(np.searchsorted(m,M*(1-5e-6))); hi=int(np.searchsorted(m,M*(1+5e-6)))
    print(f"  {r['key']} {r['formula']:>14s} M={M:.5f} -> tier rows within 5ppm: {hi-lo}")
print('\npool_meta src counts'); print(pm.src.value_counts().to_string() if 'src' in pm.columns else 'no src col')
