"""BR_TRANS step 5: refine TRANS-V to the hidden population (same formula, NOT an N1C link) and check
overlap with NETSWAP. Out: analysis/deepseek/work/bench_trans5.txt
"""
import json, hashlib, collections, pickle, numpy as np, pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors as rdmd
RDLogger.DisableLog('rdApp.*')
G = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
d = pd.read_parquet('work/isobench/features.parquet')
d = d[~d.mid.str.contains('enveda', case=False)]
z = lambda v: (v - np.nanmean(v)) / (np.nanstd(v) or 1)
L, T = {}, {}
for mid, g in d.groupby('mid'):
    if g.truth.sum() != 1 or len(g) < 2: continue
    s = np.nan_to_num(z(g.glacier_ft2.values)) + np.nan_to_num(z(g.metfrag.values)) + 0.25 * np.nan_to_num(z(g['pop'].values))
    g = g.iloc[np.argsort(-s, kind='stable')]
    L[mid] = list(g.smiles)[:25]
    T[mid] = int(np.argmax(g.truth.values[:25])) + 1 if g.truth.values[:25].any() else 0
SP = pickle.load(open('research/r1211/r6/iso_spec.pkl', 'rb'))
T0 = dict(T); L0 = {m: list(v) for m, v in L.items()}
MOL, FP = {}, {}
def mol(s):
    if s not in MOL:
        MOL[s] = Chem.MolFromSmiles(s); FP[s] = G.GetFingerprint(MOL[s]) if MOL[s] is not None else None
    return MOL[s]
def tani(x, y):
    mol(x); mol(y)
    return DataStructs.TanimotoSimilarity(FP[x], FP[y]) if FP[x] is not None and FP[y] is not None else 0.0
E = pd.read_parquet('research/r1211/r6/iso_edges.parquet'); E6 = E[E.w >= 0.6]
W = {}
for a, b, w in zip(E6.a, E6.b, E6.w):
    W[(a, b)] = W[(b, a)] = max(W.get((a, b), 0.0), w)
NB = {}
for a, b, w in zip(E6.a, E6.b, E6.w):
    if a in L and b in L:
        NB.setdefault(a, []).append((b, w)); NB.setdefault(b, []).append((a, w))
SC = {}
for m, lst in L0.items():
    base = -np.log(np.arange(1, len(lst) + 1)); N = np.zeros(len(lst))
    if m in NB:
        for b, w in NB[m]:
            lb = L0[b][:5]; p = 1 / np.arange(1, len(lb) + 1); p = p / p.sum()
            for i, c in enumerate(lst):
                N[i] += (w ** 4) * sum(pp * tani(c, j) for j, pp in zip(lb, p))
    sc = np.nan_to_num(z(base)) + LAM * np.nan_to_num(z(N)) if False else np.nan_to_num(z(base)) + 0.35 * np.nan_to_num(z(N))
    SC[m] = sc
    o = np.argsort(-sc, kind='stable'); nl = [lst[i] for i in o]
    if nl != lst:
        L[m] = nl; T[m] = (nl.index(lst[T0[m] - 1]) + 1) if T0[m] else 0
_f = {}
def formula(smi):
    if smi not in _f:
        mm = Chem.MolFromSmiles(smi); _f[smi] = rdmd.CalcMolFormula(mm) if mm is not None else None
    return _f[smi]
FM = {m: formula(L0[m][T0[m] - 1]) if T0[m] else formula(L0[m][0]) for m in L}
grp = collections.defaultdict(list)
for m in L:
    if FM[m]: grp[FM[m]].append(m)

def margin(m):
    o = L[m]
    return float(SC[m][o.index(o[0])] - SC[m][o.index(o[1])])
co = []
for f, ms in grp.items():
    by = collections.defaultdict(list)
    for m in ms: by[L[m][0]].append(m)
    for c, ml in by.items():
        if len(ml) > 1: co.append((f, c, ml))
print('collisions', len(co))
for f, c, ml in co:
    ws = [W.get((a, b), 0.0) for i, a in enumerate(ml) for b in ml[i + 1:]]
    mg = {m: margin(m) for m in ml}
    print(' %-12s n=%d maxN1Cw=%.2f margin=%s T=%s' % (f, len(ml), max(ws), [round(v, 2) for v in mg.values()], [T[m] for m in ml]))

def fires(co, pred):
    f = set()
    for _, c, ml in co:
        keep = [m for m in ml if pred(m)] if pred else ml
        if len(keep) < 2: continue
        best = max(keep, key=margin)
        for m in keep:
            if m != best: f.add(m)
    return f
def score(f):
    r = sum(T[m] == 2 for m in f); k = sum(T[m] == 1 for m in f)
    return dict(fires=len(f), resc=r, brk=k, gain=round(0.5 * (r - k), 2))
allf = fires(co, None)
print('\nall collisions      ', score(allf))
print('only non-linked pairs (hidden-population definition):',
      score(fires(co, lambda m: all(W.get((m, o), 0.0) < 0.6 for o in grp[FM[m]] if o != m))))
der2 = json.load(open('research/r1211/r6/der2.json'))
net = set(der2['fired_union'])
print('NETSWAP fires', len(net), 'overlap with TRANS-V fires', len(allf & net))
print('TRANS-V fires not in NETSWAP', sorted(allf - net))
