import pandas as pd
s = pd.read_pickle(r'analysis/deepseek/work/r5_scores_300.pkl')
print(type(s))
if isinstance(s, dict):
    print('top keys', list(s.keys()))
    rows = s['rows']
else:
    rows = s
print('n rows', len(rows))
r = rows[0]
print('row keys', list(r.keys()))
for k, v in r.items():
    if isinstance(v, list):
        print(' ', k, 'list len', len(v), 'head', v[:3])
    else:
        print(' ', k, repr(v)[:100])
if isinstance(s, dict):
    m = s.get('meta')
    print('meta', m if not isinstance(m, dict) else {k: (str(v)[:100]) for k, v in list(m.items())[:20]})
