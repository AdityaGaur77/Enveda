import pandas as pd, json, os
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
W = ROOT/'analysis/deepseek/work'
for f in ['web1208_np_q.parquet','web1208_np_cands.parquet','web1208_np_prior.pkl','web1208_coco_q.parquet','web1208_coco_cands.parquet']:
    p=W/f
    try:
        d=pd.read_parquet(p) if p.suffix=='.parquet' else pd.read_pickle(p)
        print('==',f,getattr(d,'shape',None), type(d).__name__)
        if hasattr(d,'columns'): print('cols',list(d.columns)); print(d.head(2).to_string()[:400])
        else: print(str(d)[:400])
    except Exception as e: print(f,'ERR',repr(e)[:150])
    print()
for j in ['an_np/bench.json','an_np/prepare.json','an_np/results.json']:
    p=W/j
    try:
        d=json.load(open(p))
        print('==',j,type(d).__name__, (len(d) if hasattr(d,'__len__') else ''))
        if isinstance(d,dict):
            print('keys',list(d)[:15])
            k=list(d)[0]; print('sample',k,'->',str(d[k])[:500])
        else: print(str(d)[:500])
    except Exception as e: print(j,'ERR',repr(e)[:150])
    print()
