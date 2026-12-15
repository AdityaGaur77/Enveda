"""BR_TRANS step 6: can the derivative family be made precise instead of wider? NETSWAP fires when ONE
neighbour supports promoting rank 2. Two test-set-level tightenings, priced on the same post-N1C lists:

  - SUP2: fire only when >= 2 distinct neighbours support the same promotion (hub consensus)
  - MUTUAL: fire only when the support is reciprocal across the edge (b1 -> a2 and a1 -> b2)

NETSWAP (support >= 1, per edge) is the reference. Out: analysis/deepseek/work/bench_trans6.txt
"""
import json, hashlib, pickle, numpy as np, pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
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
def contains(x, y):
    mx, my = mol(x), mol(y)
    if mx is None or my is None: return False
    big, small = (mx, my) if mx.GetNumHeavyAtoms() >= my.GetNumHeavyAtoms() else (my, mx)
    return big.GetNumHeavyAtoms() > small.GetNumHeavyAtoms() and big.HasSubstructMatch(small)
def dm(a, b):
    sh = set(SP.get(a, {})) & set(SP.get(b, {}))
    return min((abs(SP[a][k][2] - SP[b][k][2]) for k in sh), default=0.0)
E = pd.read_parquet('research/r1211/r6/iso_edges.parquet'); E = E[E.w >= 0.6]
edges = [(a, b, w) for a, b, w in zip(E.a, E.b, E.w) if a in L and b in L and dm(a, b) > 0.5]
NB = {}
for a, b, w in edges:
    NB.setdefault(a, []).append((b, w)); NB.setdefault(b, []).append((a, w))
# post-N1C lists
for m, lst in L0.items():
    base = -np.log(np.arange(1, len(lst) + 1)); N = np.zeros(len(lst))
    if m in NB:
        for b, w in NB[m]:
            lb = L0[b][:5]; p = 1 / np.arange(1, len(lb) + 1); p = p / p.sum()
            for i, c in enumerate(lst):
                N[i] += (w ** 4) * sum(pp * tani(c, j) for j, pp in zip(lb, p))
    o = np.argsort(-(np.nan_to_num(z(base)) + 0.35 * np.nan_to_num(z(N))), kind='stable'); nl = [lst[i] for i in o]
    if nl != lst:
        L[m] = nl; T[m] = (nl.index(lst[T0[m] - 1]) + 1) if T0[m] else 0
print('lists', len(L), 'r1', sum(v == 1 for v in T.values()), 'r2', sum(v == 2 for v in T.values()), 'edges', len(edges))
def der(a, b):
    a1, a2 = L[a][:2]; b1 = L[b][0]
    return contains(a2, b1) and not contains(a1, b1)
def sim(a, b):
    a1, a2 = L[a][:2]; b1 = L[b][0]
    return tani(a2, b1) >= 0.6 and tani(a2, b1) > tani(a1, b1) + 0.2
def fire(pred, minsup=1, mutual=False):
    sup = {}
    for a in NB:
        s = set()
        for b, w in NB[a]:
            if pred(a, b) and (not mutual or pred(b, a)): s.add(b)
        if len(s) >= minsup: sup[a] = s
    return sup
def score(f):
    r = sum(T[m] == 2 for m in f); k = sum(T[m] == 1 for m in f)
    return dict(fires=len(f), resc=r, brk=k, gain=round(0.5 * (r - k), 2))
hv = lambda m: int(hashlib.md5(m.encode()).hexdigest(), 16) % 2
rng = np.random.default_rng(11); tt = np.array([T[m] for m in L])
for name, pred, ms, mu in (('DER sup1 (NETSWAP ref)', der, 1, False), ('DER sup2 hub', der, 2, False),
                           ('DER mutual', der, 1, True), ('DER sup2+mutual', der, 2, True),
                           ('SIM sup1 (NETSWAP ref)', sim, 1, False), ('SIM sup2 hub', sim, 2, False),
                           ('SIM mutual', sim, 1, True), ('SIM sup2+mutual', sim, 2, True)):
    sup = fire(pred, ms, mu); f = set(sup)
    jj = [0.5 * ((tt[s] == 2).sum() - (tt[s] == 1).sum()) for s in (rng.choice(len(tt), len(f), replace=False) for _ in range(2000))] if f else [0]
    print('%-26s %s jitter_p95 %+.2f halves %s' % (name, score(f), np.quantile(jj, .95),
          [round(0.5 * (sum(T[m] == 2 for m in f if hv(m) == h) - sum(T[m] == 1 for m in f if hv(m) == h)), 1) for h in (0, 1)]))
