import pandas as pd, pickle, json, numpy as np
pd.set_option('display.width', 250)
W='analysis/deepseek/work/'
for f in ['r5_pool_cands_tims.parquet']:
    d = pd.read_parquet(W+f)
    print('='*20, f, d.shape, list(d.columns))
    print(d.head(4).to_string())
    print()
print('='*20, 'r5_scores_300 head')
r = pickle.load(open(W+'r5_scores_300.pkl','rb'))
print(type(r), list(r.keys()) if isinstance(r,dict) else '')
rows = r['rows'] if isinstance(r,dict) and 'rows' in r else r
print('n rows', len(rows))
print('row keys', list(rows[0].keys()))
for k,v in rows[0].items():
    print(' ', k, type(v).__name__, (np.shape(v) if hasattr(v,'__len__') else v))
print()
print('='*20, 'r5_pool_stats_tims.json')
j = json.load(open(W+'r5_pool_stats_tims.json'))
def walk(o, d=0):
    if isinstance(o,dict):
        for k,v in list(o.items())[:12]:
            if isinstance(v,(dict,list)):
                print('  '*d, k, type(v).__name__, len(v))
                if d<2: walk(v,d+1)
            else:
                print('  '*d, k, ':', repr(v)[:120])
    elif isinstance(o,list) and o:
        print('  '*d, 'list sample', repr(o[0])[:200])
walk(j)
