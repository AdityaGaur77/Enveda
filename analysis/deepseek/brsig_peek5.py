import json, pandas as pd
W = 'analysis/deepseek/work/'
for f in ['isobench/scores_glacier.json', 'isobench/scores_glacier_all.json']:
    try:
        d = json.load(open(W + f))
        ks = list(d.keys())[:5]
        print(f, type(d), 'n', len(d), 'sample keys', ks)
        v = d[ks[0]]
        print('  sample val type', type(v), (list(v.keys())[:3] if isinstance(v, dict) else str(v)[:100]))
    except Exception as e:
        print(f, 'ERR', repr(e))
q5 = pd.read_parquet(W + 'r5_queries2.parquet')
s5k = set(str(r['qk']) for r in pd.read_pickle(W + 'r5_scores_300.pkl')['rows'])
try:
    d = json.load(open(W + 'isobench/scores_glacier.json'))
    ov = sum(1 for k in d if str(k) in s5k)
    print('glacier.json overlap with r5 150:', ov)
except Exception as e:
    print('ERR', e)
