"""JN (r1212): joint network inference vs N1C on the R6 linked bench (1,236 NON-example isobench lists, real N1C links).
Base order = z(glacier_ft2)+z(metfrag)+0.25 z(pop) stand-in (as R6), top 25. Edges: research/r1211/r6/iso_edges.parquet, w >= TAU.
Every method scores candidate c of molecule m as  S = z(-ln rank) + LAM * z(N_m(c)),  N_m(c) = sum_b w_b^4 * conf_b * sum_j p_b(j) tani(c, j).
  N1C    : one pass, p_b = 1/rank over b's top 5 (normalised), conf_b = 1      (= cell_15, the board-proven +0.010 stage)
  ITER   : N1C repeated K times, each pass reads the neighbours' UPDATED lists
  MF     : mean-field: p_b = softmax(S_b / TEMP) over b's top 25, iterated to a fixed point (ZODIAC-like, no sampling)
  FUSION : N1C, but conf_b = p_b(top1) from the MF softmax of b's BASE scores (confident neighbours count more, NAP 'Fusion')
Controls: shuffled edges (same degree, random partner sharing an adduct, 100 draws); halves md5(mid) % 2.
Gain units = sum of (1/rank_after - 1/rank_before) over all lists, measured on top of the BASE order; delta vs N1C reported.
Out: research/r1212/jn_bench.json"""
import json, hashlib, sys, numpy as np, pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog('rdApp.*')
TAU = 0.6
G = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
d = pd.read_parquet('work/isobench/features.parquet'); d = d[~d.mid.str.contains('enveda', case=False)]
z = lambda v: (v - np.nanmean(v)) / (np.nanstd(v) or 1)
L, T = {}, {}
for mid, g in d.groupby('mid'):
    if g.truth.sum() != 1 or len(g) < 2: continue
    s = np.nan_to_num(z(g.glacier_ft2.values)) + np.nan_to_num(z(g.metfrag.values)) + 0.25 * np.nan_to_num(z(g['pop'].values))
    g = g.iloc[np.argsort(-s, kind='stable')][:25]
    L[mid] = list(g.smiles); T[mid] = int(np.argmax(g.truth.values)) + 1 if g.truth.values.any() else 0
E = pd.read_parquet('research/r1211/r6/iso_edges.parquet'); E = E[E.w >= TAU]
E = E[E.a.isin(L) & E.b.isin(L)]
NODES = sorted(set(E.a) | set(E.b))
FP = {}
def fp(s):
    if s not in FP:
        m = Chem.MolFromSmiles(s); FP[s] = G.GetFingerprint(m) if m is not None else None
    return FP[s]
SIM = {}   # (a, b) -> 25x25 Tanimoto matrix between a's and b's lists
def simm(a, b):
    if (a, b) not in SIM:
        fa, fb = [fp(s) for s in L[a]], [fp(s) for s in L[b]]
        M = np.zeros((len(fa), len(fb)))
        for i, x in enumerate(fa):
            if x is None: continue
            ok = [j for j, y in enumerate(fb) if y is not None]
            M[i, ok] = DataStructs.BulkTanimotoSimilarity(x, [fb[j] for j in ok])
        SIM[(a, b)] = M; SIM[(b, a)] = M.T
    return SIM[(a, b)]
Zs = lambda v: (v - v.mean()) / (v.std() + 1e-9)
BASE = {m: Zs(-np.log(np.arange(1, len(L[m]) + 1))) for m in L}
rr = lambda t: 1 / t if t else 0.

def nbrs(edges):
    NB = {}
    for a, b, w in edges: NB.setdefault(a, []).append((b, w)); NB.setdefault(b, []).append((a, w))
    return NB

def rankprob(order, k=5):
    p = np.zeros(len(order)); top = order[:k]; p[top] = 1 / np.arange(1, len(top) + 1); return p / p.sum()

def softmax(s, t):
    e = np.exp((s - s.max()) / t); return e / e.sum()

def run(NB, method, LAM=0.35, K=3, TEMP=0.5):
    S = {m: BASE[m].copy() for m in L}
    orders = {m: np.arange(len(L[m])) for m in L}
    conf = {m: 1.0 for m in L}
    if method == 'FUSION':
        conf = {m: float(softmax(BASE[m], TEMP).max()) for m in L}
    passes = 1 if method in ('N1C', 'FUSION') else K
    for _ in range(passes):
        newS = {}
        for m, nb in NB.items():
            N = np.zeros(len(L[m]))
            for b, w in nb:
                p = softmax(S[b], TEMP) if method == 'MF' else rankprob(orders[b])
                N += (w ** 4) * conf[b] * (simm(m, b) @ p)
            newS[m] = BASE[m] + LAM * Zs(N)
        for m, s in newS.items():
            S[m] = s; orders[m] = np.argsort(-s, kind='stable')
    t_after = {}
    for m in L:
        o = list(orders[m]); t_after[m] = (o.index(T[m] - 1) + 1) if T[m] else 0
    return t_after

def summary(t_after, idx=None):
    ms = [m for m in L if idx is None or idx(m)]
    g = np.array([rr(t_after[m]) - rr(T[m]) for m in ms])
    ch = sum(1 for m in ms if t_after[m] != T[m] and (t_after[m] == 1 or T[m] == 1))
    return dict(gain=round(float(g.sum()), 2), rank1_changes=int(ch), rescue=int(sum((T[m] != 1) and t_after[m] == 1 for m in ms)),
                brk=int(sum(T[m] == 1 and t_after[m] != 1 for m in ms)))

H = {m: int(hashlib.md5(m.encode()).hexdigest(), 16) % 2 for m in L}
NB = nbrs(zip(E.a, E.b, E.w))
CONFIGS = [('N1C', {}), ('ITER', dict(K=2)), ('ITER', dict(K=4)), ('MF', dict(TEMP=0.5, K=5)), ('MF', dict(TEMP=1.0, K=5)),
           ('MF', dict(TEMP=0.25, K=5)), ('FUSION', dict(TEMP=0.5)), ('FUSION', dict(TEMP=1.0)),
           ('N1C', dict(LAM=0.6)), ('MF', dict(TEMP=0.5, K=5, LAM=0.6))]
out = dict(lists=len(L), linked=len(NB), edges=len(E), r1_right=sum(v == 1 for v in T.values()), r2_right=sum(v == 2 for v in T.values()))
# shuffled-edge graphs: same degree per node, random partner sharing an adduct (iso_spec adduct keys)
import pickle
SP = pickle.load(open('research/r1211/r6/iso_spec.pkl', 'rb'))
ad = {m: set(SP.get(m, {})) for m in L}; keys = [m for m in L if ad[m]]
rng = np.random.default_rng(0)
def shuffled():
    ed = []
    for a, b, w in zip(E.a, E.b, E.w):
        for _ in range(50):
            c = keys[rng.integers(len(keys))]
            if c != a and ad[a] & ad[c]: ed.append((a, c, w)); break
    return nbrs(ed)
SH = [shuffled() for _ in range(int(sys.argv[1]) if len(sys.argv) > 1 else 40)]
for name, kw in CONFIGS:
    key = name + ''.join(f' {k}={v}' for k, v in kw.items())
    t = run(NB, name, **kw)
    r = summary(t); r['half0'] = summary(t, lambda m: H[m] == 0)['gain']; r['half1'] = summary(t, lambda m: H[m] == 1)['gain']
    sg = [summary(run(s, name, **kw))['gain'] for s in SH]
    r['shuffled_mean'] = round(float(np.mean(sg)), 2); r['shuffled_p95'] = round(float(np.quantile(sg, .95)), 2)
    out[key] = r; print(key, r, flush=True)
json.dump(out, open('research/r1212/jn_bench.json', 'w'), indent=1)
