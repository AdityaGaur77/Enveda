import pickle, pandas as pd, json
pd.set_option('display.width', 250)
f='research/r1210/visible_truth.pkl'
o = pickle.load(open(f,'rb'))
print(f, type(o), len(o) if hasattr(o,'__len__') else '')
if isinstance(o, dict):
    ks = list(o.keys())[:5]
    print('keys sample', ks)
    for k in ks: print(' ', k, '->', repr(o[k])[:200])
elif isinstance(o, pd.DataFrame):
    print(o.head(10).to_string()); print(list(o.columns))
print()
d = pd.read_csv('work/vis_truth.csv')
print('vis_truth.csv', d.shape, list(d.columns))
print(d.head(5).to_string())
