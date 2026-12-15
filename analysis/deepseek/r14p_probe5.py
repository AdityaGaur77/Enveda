import pandas as pd, os, pickle, numpy as np
W = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work'
q = pd.read_parquet(os.path.join(W,'web1208_np_q.parquet'))
print('np_q', q.shape, q.columns.tolist()); print(q.head(3).to_string()[:800])
c = pd.read_parquet(os.path.join(W,'web1208_np_cands.parquet'))
print('np_cands', c.shape, c.columns.tolist()); print(c.head(3).to_string()[:800])
s = pickle.load(open(os.path.join(W,'web1208_np_scores.pkl'),'rb'))
print('scores type', type(s), list(s)[:5] if isinstance(s,dict) else '')
if isinstance(s, dict):
    for k in list(s)[:3]:
        print(k, type(s[k]), str(s[k])[:300])
print()
# also coco bench
for f in ['web1208_coco_q.parquet','web1208_coco_cands.parquet']:
    d = pd.read_parquet(os.path.join(W,f)); print(f, d.shape, d.columns.tolist())
    print(d.head(2).to_string()[:600])
print()
# tims benches
for f in ['r9_san_tims.csv','r5_clean150.parquet']:
    d = pd.read_csv(os.path.join(W,f)) if f.endswith('csv') else pd.read_parquet(os.path.join(W,f))
    print(f, d.shape, d.columns.tolist()); print(d.head(3).to_string()[:800]); print()
