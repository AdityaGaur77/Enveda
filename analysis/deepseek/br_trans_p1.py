"""BR_TRANS step 1: profile same-formula (isomer) groups on the R6 non-example bench, post-N1C,
   and price the 'shared leader = at most one right' veto.

Rule TRANS-V: two lists with the SAME molecular formula carry the same rank-1 structure c.
  Their truths are different structures, so at most one list can be right. Keep c in the list with the
  larger z-margin (s1-s2), swap ranks 1<->2 in the others.
Controls: jitter (same fire count, random lists, 2000), random-tie (swap a random member of each tied
  set instead of the max-margin one, 200 draws), halves md5(mid) mod 2.
Out: analysis/deepseek/work/bench_trans.txt
"""
import json, hashlib, collections, numpy as np, pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator, rdMolDescriptors as rdmd
RDLogger.DisableLog('rdApp.*')

G = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
d = pd.read_parquet('work/isobench/features.parquet')
d = d[~d.mid.str.contains('enveda', case=False)]
z = lambda v: (v - np.nanmean(v)) / (np.nanstd(v) or 1)

L, T, S = {}, {}, {}
for mid, g in d.groupby('mid'):
    if g.truth.sum() != 1 or len(g) < 2:
        continue
    s = np.nan_to_num(z(g.glacier_ft2.values)) + np.nan_to_num(z(g.metfrag.values)) + 0.25 * np.nan_to_num(z(g['pop'].values))
    g = g.iloc[np.argsort(-s, kind='stable')]
    L[mid] = list(g.smiles)[:25]
    T[mid] = int(np.argmax(g.truth.values[:25])) + 1 if g.truth.values[:25].any() else 0
print('lists', len(L), 'r1', sum(v == 1 for v in T.values()), 'r2', sum(v == 2 for v in T.values()))
T0 = dict(T); L0 = {m: list(v) for m, v in L.items()}

# ---- N1C soft rerank (same as der2.py)
import pickle, os
SP = pickle.load(open('research/r1211/r6/iso_spec.pkl', 'rb'))
E = pd.read_parquet('research/r1211/r6/iso_edges.parquet'); E = E[E.w >= 0.6]
MOL, FP = {}, {}
def mol(s):
    if s not in MOL:
        MOL[s] = Chem.MolFromSmiles(s)
        FP[s] = G.GetFingerprint(MOL[s]) if MOL[s] is not None else None
    return MOL[s]
def tani(x, y):
    mol(x); mol(y)
    return DataStructs.TanimotoSimilarity(FP[x], FP[y]) if FP[x] is not None and FP[y] is not None else 0.0
LAM = 0.35
NB = {}
for a, b, w in zip(E.a, E.b, E.w):
    if a in L and b in L:
        NB.setdefault(a, []).append((b, w)); NB.setdefault(b, []).append((a, w))
SC = {}
moved = 0
for m, lst in L.items():
    base = -np.log(np.arange(1, len(lst) + 1)); N = np.zeros(len(lst))
    if m in NB:
        for b, w in NB[m]:
            lb = L0[b][:5]; p = 1 / np.arange(1, len(lb) + 1); p = p / p.sum()
            for i, c in enumerate(lst):
                N[i] += (w ** 4) * sum(pp * tani(c, j) for j, pp in zip(lb, p))
    sc = np.nan_to_num(z(base)) + LAM * np.nan_to_num(z(N))
    SC[m] = sc
    o = np.argsort(-sc, kind='stable'); nl = [lst[i] for i in o]
    if nl != lst:
        moved += 1
        L[m] = nl; T[m] = (nl.index(lst[T0[m] - 1]) + 1) if T0[m] else 0
print('N1C moved', moved, 'r1 after', sum(v == 1 for v in T.values()), 'r2 after', sum(v == 2 for v in T.values()))

# ---- formula of each list (any candidate; use truth smiles)
_f = {}
def formula(smi):
    if smi not in _f:
        m = Chem.MolFromSmiles(smi)
        _f[smi] = rdmd.CalcMolFormula(m) if m is not None else None
    return _f[smi]
FM = {m: formula(L0[m][T0[m] - 1]) if T0[m] else formula(L0[m][0]) for m in L}
print('lists with formula', sum(v is not None for v in FM.values()))

grp = collections.defaultdict(list)
for m in L:
    if FM[m]:
        grp[FM[m]].append(m)
print('formula groups', len(grp), 'size hist', dict(sorted(collections.Counter(len(v) for v in grp.values()).items())))
print('lists in a group of >=2', sum(len(v) for v in grp.values() if len(v) > 1))

# candidate overlap inside groups
j25, j5 = [], []
for f, ms in grp.items():
    if len(ms) < 2: continue
    for i in range(len(ms)):
        for j in range(i + 1, len(ms)):
            A, B = set(L[ms[i]]), set(L[ms[j]])
            j25.append(len(A & B) / len(A | B))
            A, B = set(L[ms[i]][:5]), set(L[ms[j]][:5])
            j5.append(len(A & B) / len(A | B))
print('pairs in formula groups', len(j25), 'jaccard25 median %.3f' % np.median(j25), 'jaccard5 median %.3f' % np.median(j5))

def coll(groups, lists):
    out = []
    for f, ms in groups.items():
        by = collections.defaultdict(list)
        for m in ms:
            by[lists[m][0]].append(m)
        for c, ml in by.items():
            if len(ml) > 1:
                out.append((f, c, ml))
    return out

for tag, LL, TT in (('pre-N1C', L0, T0), ('post-N1C', L, T)):
    co = coll(grp, LL)
    print('\n[%s] leader collisions: %d covering %d lists' % (tag, len(co), sum(len(c[2]) for c in co)))
    # outcome census of the tied lists
    cnt = collections.Counter()
    for f, c, ml in co:
        for m in ml: cnt[TT[m]] += 1
    print('  truth rank of tied lists', dict(cnt))
    # margin of rank1 over rank2
    def margin(m):
        sc = SC[m] if tag == 'post-N1C' else None
        if sc is None: return 0.0
        order = [LL[m].index(x) for x in LL[m]]
        return float(sc[order[0]] - sc[order[1]])
    win = 0
    for f, c, ml in co:
        mg = {m: margin(m) for m in ml}
        best = max(ml, key=lambda m: mg[m])
        win += 1 if TT[best] == 1 else 0
    print('  max-margin member is right: %d / %d' % (win, len(co)))

# ---- the rule on post-N1C lists
def fires_and_gain(co, choose='margin', rng=None):
    f = set()
    for _, c, ml in co:
        if len(ml) < 2: continue
        if choose == 'margin':
            mg = {}
            for m in ml:
                o = L[m]
                mg[m] = float(SC[m][o.index(o[0])] - SC[m][o.index(o[1])])
            best = max(ml, key=lambda m: mg[m])
        else:
            best = ml[rng.integers(len(ml))]
        for m in ml:
            if m != best: f.add(m)
    r = sum(T[m] == 2 for m in f); k = sum(T[m] == 1 for m in f)
    return f, dict(fires=len(f), resc=r, brk=k, gain=round(0.5 * (r - k), 2))

co = coll(grp, L)
f, sc_ = fires_and_gain(co, 'margin')
print('\n[TRANS-V post-N1C]', sc_)
print('  fired lists: ', [(m, FM[m], L[m][0][:28], T[m]) for m in sorted(f)][:20])
rng = np.random.default_rng(3)
tt = np.array([T[m] for m in L])
jj = [0.5 * ((tt[s] == 2).sum() - (tt[s] == 1).sum()) for s in (rng.choice(len(tt), len(f), replace=False) for _ in range(2000))]
print('  jitter p95', round(float(np.quantile(jj, .95)), 2), 'mean', round(float(np.mean(jj)), 2))
rt = [fires_and_gain(co, 'random', rng)[1]['gain'] for _ in range(200)]
print('  random-tie p95', round(float(np.quantile(rt, .95)), 2), 'mean', round(float(np.mean(rt)), 2))
hv = lambda m: int(hashlib.md5(m.encode()).hexdigest(), 16) % 2
print('  halves', [round(0.5 * (sum(T[m] == 2 for m in f if hv(m) == h) - sum(T[m] == 1 for m in f if hv(m) == h)), 2) for h in (0, 1)],
      'fires per half', [sum(hv(m) == h for m in f) for h in (0, 1)])

json.dump({'lists': len(L), 'groups': len(grp), 'collisions_post': len(co),
           'rule': sc_, 'jitter_p95': float(np.quantile(jj, .95)), 'fired': sorted(f)},
          open('analysis/deepseek/work/bench_trans.json', 'w'), indent=1)
print('\nsaved work/bench_trans.json')
