import json, math, os, sys
import numpy as np

OUT = os.path.dirname(os.path.abspath(__file__))
s = json.load(open(os.path.join(OUT, 'scores_jnliang4_bench_npc.json'), encoding='utf-8'))
t = json.load(open(os.path.join(OUT, 'scores_jnliang4_bench_npc_timings.json'), encoding='utf-8'))
print('mids scored:', len(s), '| n:', t.get('n'), '| elapsed_s:', round(t.get('elapsed_s', 0)), '| threads:', t.get('threads'))
print('per-mol seconds:', {k: round(v, 2) for k, v in t['per_mol_s'].items()})
allfin = {0: [], 1: [], 2: [], 3: []}
n_c = n_none = n_all4 = 0
for mid, d in s.items():
    for smi, v in d.items():
        if v is None:
            n_none += 1
            continue
        n_c += 1
        fin = [x is not None and math.isfinite(x) for x in v]
        for i in range(4):
            if fin[i]:
                allfin[i].append(v[i])
        if all(fin):
            n_all4 += 1
print('scored (mol,cand):', n_c, '| null entries:', n_none, '| all-4 finite:', n_all4)
for i, name in enumerate(('v10', 'v9', 'cp', 'v11')):
    a = np.array(allfin[i])
    print(f'{name:4s} n={len(a):6d} min={a.min():.4f} med={np.median(a):.4f} max={a.max():.4f}')
