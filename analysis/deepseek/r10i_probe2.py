import pandas as pd, numpy as np, pickle, json, os
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 80)
W='analysis/deepseek/work/'

d=pd.read_parquet('work/hardbench/baseline_ranks.parquet')
print('baseline_ranks', d.shape); print(list(d.columns)); print(d.head(5).to_string())

for f in ['bench_hard.parquet','bench_hard_mols.parquet']:
    p='work/hardbench/'+f
    if os.path.exists(p):
        x=pd.read_parquet(p); print('\n',f,x.shape); print(list(x.columns)); print(x.head(3).to_string())

c=pd.read_parquet(W+'r5_pool_cands.parquet')
print('\nr5 src counts', c.src.value_counts().to_dict(), 'n qk', c.qk.nunique())
ct=pd.read_parquet(W+'r5_pool_cands_tims.parquet')
print('tims src counts', ct.src.value_counts().to_dict(), 'n qk', ct.qk.nunique())

with open(W+'r8_tims_scores_300.pkl','rb') as fh: s=pickle.load(fh)
print('\nr8 tims scores type', type(s))
if isinstance(s,dict):
    k=list(s)[0]; print('n keys',len(s),'first',k, type(s[k]))
    print(s[k] if not isinstance(s[k],(list,dict)) else str(s[k])[:600])
with open(W+'r9_pipe.json') as fh: r=json.load(fh)
print('\nr9 keys', list(r)[:20])
print(json.dumps(r, indent=1)[:1200])
