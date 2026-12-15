import json, math, os, sys
import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))
s = json.load(open(os.path.join(OUT, 'smoke2.json'), encoding='utf-8'))
t = json.load(open(os.path.join(OUT, 'smoke2_timings.json'), encoding='utf-8'))
print('mids scored:', len(s), '| n:', t.get('n'), '| elapsed_s:', t.get('elapsed_s'), '| threads:', t.get('threads'))
print('per-mol seconds:', {k: round(v, 2) for k, v in t['per_mol_s'].items()})
n_c = n_none = 0
allfin = {0: [], 1: [], 2: [], 3: []}
for mid, d in s.items():
    for smi, v in d.items():
        if v is None:
            n_none += 1
            continue
        n_c += 1
        for i in range(4):
            if v[i] is not None and math.isfinite(v[i]):
                allfin[i].append(v[i])
print('scored (mol,cand):', n_c, '| null entries:', n_none)
for i, name in enumerate(('v10', 'v9', 'cp', 'v11')):
    a = np.array(allfin[i])
    print(f'{name:4s} n={len(a):6d} min={a.min():.4f} med={np.median(a):.4f} max={a.max():.4f}')
# sanity: truth-vs-leader sign checks come later; here just non-degeneracy
