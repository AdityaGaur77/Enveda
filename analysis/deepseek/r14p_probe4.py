import pandas as pd, os, pickle, numpy as np
W = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work'
for f in ['web1208_v69_cands.parquet','web1208_v69_q.parquet']:
    d = pd.read_parquet(os.path.join(W,f))
    print('==',f,d.shape); print(d.columns.tolist()); print(d.head(4).to_string()[:1500]); print(d.dtypes); print()
with open(os.path.join(W,'web1208_v69_scores.pkl'),'rb') as fh:
    s = pickle.load(fh)
print('scores type', type(s))
if isinstance(s, dict):
    ks = list(s)[:5]; print('keys', list(s)[:10]); 
    v = s[ks[0]]; print('val type', type(v));
    print(str(v)[:800])
elif isinstance(s, pd.DataFrame):
    print(s.shape, s.columns.tolist()); print(s.head())

pb = r'C:\Users\adity\Downloads\Enveda\ext\dmitriigluzdov__casmi26-natural-product-panel-benchmark'
for f in ['main_candidates.parquet']:
    d = pd.read_parquet(os.path.join(pb,f))
    print('==',f,d.shape); print(d.columns.tolist()); print(d.head(5).to_string()[:2500]); print(d.dtypes); print()
