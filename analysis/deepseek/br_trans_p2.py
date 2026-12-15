"""BR_TRANS step 2: mass-difference families WITHOUT a spectral-cosine gate.

R6 NETSWAP can only use pairs that pass the N1C cosine gate (>= .6). A plant-NP series (aglycone,
glycoside, glucuronide, acetyl, ...) often has quite different MS2, so the pair is invisible to N1C.
Here the edge is only the mass difference: same adduct, dm > 0.5 Da, and dm within 3 mDa of one of a
short list of common biosynthetic substitutions. Then the R6 DER / SIM tests are applied (post-N1C lists).

Out: analysis/deepseek/work/bench_trans2.txt
"""
import json, hashlib, pickle, collections, numpy as np, pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog('rdApp.*')

DELTA = {
    'CH2': 14.015650, 'O': 15.994915, 'H2': 2.015650, 'CO': 27.994915, 'CO2': 43.989830,
    'H2O': 18.010565, 'C2H2': 26.015650, 'C2H4': 28.031300, 'NH': 15.010899, 'O2': 31.989829,
    'CH2O': 30.010565, 'C2H2O': 42.010565, 'C2H4O': 44.026215, 'C3H2O3': 86.000394,
    'C6H10O5': 162.052824, 'C6H8O6': 176.032089, 'C6H10O4': 146.057909, 'C5H8O4': 132.042259,
    'C6H12O6': 180.063389, 'SO3': 79.956815, 'C2H2O2': 58.005479, 'C4H6O3': 102.031694,
    'C2H6O': 46.041865, 'C3H6O': 58.041865, 'C4H8O': 72.057515, 'C5H10O4': 134.057909,
}
TOL = 0.003
import sys, os
sys.argv = [sys.argv[0], os.environ.get('TAU', '0.6')]
src = open('research/r1211/r6/der.py', encoding='utf8').read()
pre = src.split("N = nbrs_from(zip(E.a, E.b))")[0].replace(
    "L[mid] = list(g.smiles)[:2]; T[mid] = int(np.argmax(g.truth.values)) + 1",
    "L[mid] = list(g.smiles)[:25]; T[mid] = int(np.argmax(g.truth.values[:25])) + 1 if g.truth.values[:25].any() else 0")
exec(pre)
del E
LAM = 0.35; Z = lambda v: (v - v.mean()) / (v.std() + 1e-9)
N1C = set()
_E = pd.read_parquet('research/r1211/r6/iso_edges.parquet'); _E = _E[_E.w >= 0.6]
for a, b in zip(_E.a, _E.b):
    N1C.add((a, b)); N1C.add((b, a))
del _E

# --- N1C soft rerank (post-N1C lists, as der2.py)
NB = {}
E = pd.read_parquet('research/r1211/r6/iso_edges.parquet'); E = E[E.w >= 0.6]
for a, b, w in zip(E.a, E.b, E.w):
    if a in L and b in L:
        NB.setdefault(a, []).append((b, w)); NB.setdefault(b, []).append((a, w))
L0 = {m: list(v) for m, v in L.items()}; T0 = dict(T)
for m, lst in L0.items():
    base = -np.log(np.arange(1, len(lst) + 1)); N = np.zeros(len(lst))
    if m in NB:
        for b, w in NB[m]:
            lb = L0[b][:5]; p = 1 / np.arange(1, len(lb) + 1); p = p / p.sum()
            for i, c in enumerate(lst):
                N[i] += (w ** 4) * sum(pp * tani(c, j) for j, pp in zip(lb, p))
    o = np.argsort(-(Z(base) + LAM * Z(N)), kind='stable'); nl = [lst[i] for i in o]
    if nl != lst:
        L[m] = nl; T[m] = (nl.index(lst[T0[m] - 1]) + 1) if T0[m] else 0
print('lists', len(L), 'r1', sum(v == 1 for v in T.values()), 'r2', sum(v == 2 for v in T.values()))

# --- per-adduct mass table
AD = {m: {k: v[2] for k, v in SP.get(m, {}).items()} for m in L}
byl = collections.defaultdict(list)
for m, dd in AD.items():
    for k, mu in dd.items():
        byl[k].append((mu, m))
edges = {}   # (a,b) -> sorted list of delta names
for k, rows in byl.items():
    rows.sort()
    mus = np.array([r[0] for r in rows])
    for name, dv in DELTA.items():
        lo = np.searchsorted(mus, mus + dv - TOL, 'left')
        hi = np.searchsorted(mus, mus + dv + TOL, 'right')
        for i in range(len(rows)):
            for j in range(lo[i], hi[i]):
                if j <= i:
                    continue
                a, b = rows[i][1], rows[j][1]
                if a == b:
                    continue
                edges.setdefault((a, b), [])
                if name not in edges[(a, b)]:
                    edges[(a, b)].append(name)
M = [(a, b) for (a, b) in edges]
print('mass-only edges', len(M), 'lists touched', len({x for e in M for x in e}))
new = [(a, b) for (a, b) in M if (a, b) not in N1C]
print('edges NOT in the N1C graph', len(new), 'lists touched by a new edge', len({x for e in new for x in e}))
print('delta use', collections.Counter(n for v in edges.values() for n in v).most_common(12))

def nbrs_from(edges_):
    N = {}
    for a, b in edges_:
        if a in L and b in L and dm(a, b) > 0.5:
            N.setdefault(a, []).append(b); N.setdefault(b, []).append(a)
    return N

NR = nbrs_from(M)
f1, ft, fj = rules(NR)
print('\n[DER-mass]', score(f1))
print('[SIM-mass]', score(ft))
print('[UNION-mass]', score(f1 | ft), 'overlap', len(f1 & ft))
print('fired', [(m, T[m]) for m in sorted(f1 | ft)][:40])
rng = np.random.default_rng(9); tt = np.array([T[m] for m in L])
hv = lambda m: int(hashlib.md5(m.encode()).hexdigest(), 16) % 2
for name, f in (('DER-mass', f1), ('SIM-mass', ft), ('UNION-mass', f1 | ft)):
    jj = [0.5 * ((tt[s] == 2).sum() - (tt[s] == 1).sum()) for s in (rng.choice(len(tt), len(f), replace=False) for _ in range(2000))] if f else [0]
    print('%-11s jitter p95 %+.2f  halves %s' % (name, np.quantile(jj, .95),
          [round(0.5 * (sum(T[m] == 2 for m in f if hv(m) == h) - sum(T[m] == 1 for m in f if hv(m) == h)), 1) for h in (0, 1)]))
