import json, numpy as np, pandas as pd
from collections import defaultdict
E = json.load(open('analysis/deepseek/led_n1c_edges.json'))
pairs = [tuple(k.split('|')) for k in E['edges']]
print('edges', len(pairs))
subs = {
 'negmode': 'analysis/negmode/work/submission.csv',
 'negmode_pre_vt': 'analysis/negmode/work/submission_before_vt.csv',
 'p487': 'kaggle/p487_out/submission.csv',
}
L = {}
for name, p in subs.items():
    d = pd.read_csv(p, dtype=str, keep_default_na=False)
    L[name] = {m: [x for x in s.split(';') if x] for m, s in zip(d.molecule_id.astype(str), d.smiles)}
    print(name, len(L[name]), 'median len', np.median([len(v) for v in L[name].values()]))
a, b = L['negmode'], L['p487']
print('list overlap negmode vs p487 (mean jaccard)', np.mean([len(set(a[m]) & set(b[m])) / max(1, len(set(a[m]) | set(b[m]))) for m in a if m in b]))

def stats(Lx, pairs, tag):
    r1_same = r1_hit = 0
    ranks, jac = [], []
    supp = defaultdict(set)
    for x, y in pairs:
        A, B = Lx.get(x, []), Lx.get(y, [])
        if not A or not B:
            continue
        sa, sb = set(A), set(B)
        jac.append(len(sa & sb) / max(1, len(sa | sb)))
        r1_same += A[0] == B[0]
        if B[0] in sa:
            r1_hit += 1; ranks.append(A.index(B[0]) + 1)
        for c in B[:5]:
            if c not in sa:
                supp[x].add(c)
        for c in A[:5]:
            if c not in sb:
                supp[y].add(c)
    print(f'-- {tag}: pairs {len(jac)}')
    print(f'   rank1 identical {r1_same} ({r1_same/len(jac):.3f}); B.r1 anywhere in A {r1_hit} ({r1_hit/len(jac):.3f}); median rank when present {np.median(ranks) if ranks else None}')
    print(f'   jaccard mean {np.mean(jac):.3f}  frac pairs sharing >=1 {np.mean([j>0 for j in jac]):.3f}')
    print(f'   molecules receiving novel top5 candidates {len(supp)}; median novel {np.median([len(v) for v in supp.values()]) if supp else 0}; max {max((len(v) for v in supp.values()), default=0)}')
    return jac

stats(L['negmode'], pairs, 'negmode (real edges)')
# random control: same number of random pairs
rng = np.random.default_rng(0)
mols = sorted(L['negmode'])
ctrl = [(mols[i], mols[j]) for i, j in rng.integers(0, len(mols), (len(pairs), 2)) if i != j]
stats(L['negmode'], ctrl, 'random-pair control')
