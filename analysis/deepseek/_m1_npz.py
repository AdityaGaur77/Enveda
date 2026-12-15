import json, sys
import numpy as np

p = r'C:\Users\adity\Downloads\Enveda\work\frigid\mist_rerank_fair_rows.npz'
d = np.load(p, allow_pickle=True)
keys = list(d.keys())
strata = d['strata']
print('keys', len(keys), 'strata', np.unique(strata, return_counts=True))
# one molecule
i = 0
for k in keys[:8]:
    print(k, np.asarray(d[k]).shape, np.asarray(d[k]).dtype)
print('A_0', np.asarray(d['A_0'])[:5])
print('t_0', np.asarray(d['t_0'])[:10])
print('ll_0', np.asarray(d['ll_0'])[:5])
print('tan_0', np.asarray(d['tan_0'])[:5])
n = sum(1 for k in keys if k.startswith('A_'))
print('molecules', n)
lens = [len(np.asarray(d[f'A_{j}'])) for j in range(n)]
print('list lens', min(lens), max(lens), float(np.mean(lens)))
print('tims mols', int((strata == 'tims').sum()), 'np mols', int((strata == 'np').sum()))
