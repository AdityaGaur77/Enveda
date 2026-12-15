"""Profile the REAL visible submission (400 molecules, 25 candidates each) for transductive structure:
   formula groups, rank-1 leader collisions, candidate overlap. Output: analysis/deepseek/work/vis_profile.txt
"""
import json, collections, numpy as np, pandas as pd
from rdkit import Chem, RDLogger
from rdkit.Chem import rdMolDescriptors as rdmd
RDLogger.DisableLog('rdApp.*')

import sys
SUB = sys.argv[1] if len(sys.argv) > 1 else 'analysis/uniqpost/runs/commit/submission.csv'
print('SUB', SUB)
s = pd.read_csv(SUB)
print('rows', len(s), 'cols', list(s.columns))
ids = list(s.molecule_id)
L = [str(v).split(';')[:25] for v in s.smiles]
print('cand len min/med/max', min(map(len, L)), np.median(list(map(len, L))), max(map(len, L)))

_f = {}
def formula(smi):
    if smi in _f: return _f[smi]
    m = Chem.MolFromSmiles(smi)
    _f[smi] = rdmd.CalcMolFormula(m) if m is not None else None
    return _f[smi]

lead = [l[0] for l in L]
fm = [formula(x) for x in lead]
ok = sum(f is not None for f in fm)
print('formula parsed', ok, '/', len(fm))
print('distinct rank-1 smiles', len(set(lead)), 'of', len(lead))
print('distinct rank-1 formulas', len(set(fm)))

g = collections.defaultdict(list)
for i, f in enumerate(fm):
    if f: g[f].append(i)
sizes = collections.Counter(len(v) for v in g.values())
print('formula groups', len(g))
print('size histogram', dict(sorted(sizes.items())))
print('lists in a group of >=2', sum(len(v) for v in g.values() if len(v) > 1))

# leader collisions
coll = []
for f, idx in g.items():
    if len(idx) < 2: continue
    by = collections.defaultdict(list)
    for i in idx: by[lead[i]].append(i)
    for smi, ls in by.items():
        if len(ls) > 1: coll.append((f, smi, ls))
print('leader collisions (same formula, same rank-1):', len(coll), 'covering lists', sum(len(c[2]) for c in coll))
csz = collections.Counter(len(c[2]) for c in coll)
print('collision group size hist', dict(sorted(csz.items())))
for f, smi, ls in coll[:6]:
    print(' ', f, smi[:60], ls)

# overlap of candidate sets inside formula groups (top 5 / top 25)
j5, j25 = [], []
for f, idx in g.items():
    if len(idx) < 2: continue
    for a in range(len(idx)):
        for b in range(a + 1, len(idx)):
            A, B = set(L[idx[a]][:5]), set(L[idx[b]][:5])
            j5.append(len(A & B) / len(A | B) if A | B else 0)
            A, B = set(L[idx[a]]), set(L[idx[b]])
            j25.append(len(A & B) / len(A | B) if A | B else 0)
print('pairwise jaccard top5 median %.3f  top25 median %.3f  pairs %d' % (np.median(j5), np.median(j25), len(j25)))
print('share of pairs with top5 jaccard >= .3:', round(float(np.mean(np.array(j5) >= .3)), 3))

# how many lists sit in a formula group where someone else already took their leader
fires = set()
for f, smi, ls in coll:
    fires |= set(ls)
print('lists touched by a leader collision:', len(fires))

json.dump({'groups': {f: [ids[i] for i in v] for f, v in g.items() if len(v) > 1},
           'collisions': [[f, smi, [ids[i] for i in ls]] for f, smi, ls in coll]},
          open('analysis/deepseek/work/vis_profile.json', 'w'), indent=1)
print('saved work/vis_profile.json')
