import pandas as pd, pickle, json
from pathlib import Path
W = Path(__file__).resolve().parents[2]/'analysis/deepseek/work'
for f in ['r5_pool_cands_tims.parquet','r5_clean150.parquet']:
    d=pd.read_parquet(W/f)
    print('==',f,d.shape,list(d.columns)); print(d.head(3).to_string()[:500]); print()
d=pickle.load(open(W/'r8_tims_scores_300.pkl','rb'))
print('r8 scores type',type(d).__name__, list(d)[:5] if isinstance(d,dict) else len(d))
if isinstance(d,dict):
    k=list(d)[0]; v=d[k]; print('key',k,type(v).__name__, list(v)[:5] if isinstance(v,dict) else str(v)[:300])
    try:
        kk=list(v)[0]; print('inner',kk, str(v[kk])[:300])
    except Exception as e: print(e)
