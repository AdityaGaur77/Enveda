import pickle, pandas as pd
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
W = ROOT/'analysis/deepseek/work'
for f in ['web1208_v69_scores.pkl','web1208_np_scores.pkl','web1208_coco_scores.pkl','web1208_np_prior.pkl']:
    p=W/f
    try:
        d=pickle.load(open(p,'rb'))
        print('==',f,type(d).__name__, len(d) if hasattr(d,'__len__') else '')
        if isinstance(d,dict):
            k=list(d)[0]; v=d[k]
            print('first key',k,'value type',type(v).__name__)
            print(str(v)[:400])
        elif isinstance(d,list):
            print(str(d[0])[:400])
    except Exception as e: print(f,'ERR',repr(e)[:120])
    print()
# cross-check key overlap
q=pd.read_parquet(W/'web1208_v69_q.parquet')
npq=pd.read_parquet(W/'web1208_np_q.parquet')
cq=pd.read_parquet(W/'web1208_coco_q.parquet')
print('v69 q',len(q),'np q',len(npq),'coco q',len(cq))
print('v69 in np', q.key.isin(npq.key).sum(), 'v69 in coco', q.key.isin(cq.key).sum())
print('union np+coco', len(set(npq.key)|set(cq.key)), 'all 3', len(set(q.key)|set(npq.key)|set(cq.key)))
