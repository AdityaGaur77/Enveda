"""R6 DER: derivation-pair rule on the spectral network of 1,236 NON-example isobench lists.
Edge A-B (N1C rule, mcos >= TAU, >= 6 peaks, same adduct) with mass shift |dm| > 0.5 (not isomers).
contains(x, y): the lighter structure is a substructure of the heavier one (an additive edit: +O, +CH2, +sugar, ...).
DER-1: swap A's ranks 1<->2 if some neighbour's rank 1 b1 satisfies contains(a2, b1) and not contains(a1, b1).
DER-J: per edge, the pairs (i, j) in {1,2}x{1,2} with contains(a_i, b_j); if exactly one pair and it is not (1,1),
       set both rank 1s to it (scored on both lists, each list once, first edge wins).
SIM-T (reference, = SIB-T on this bench): Tanimoto(a2, b1) >= .6 and > Tanimoto(a1, b1) + .2.
Controls: jitter (same fire count, random lists) and SHUFFLED edges (each A gets random partners with the same adduct and
the same |dm| > 0.5 condition: 200 draws). Order = z(glacier_ft2)+z(metfrag)+0.25 z(pop) stand-in. Out: der.json"""
import json, pickle, sys, numpy as np, pandas as pd
from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import rdFingerprintGenerator
RDLogger.DisableLog('rdApp.*')
TAU = float(sys.argv[1]) if len(sys.argv) > 1 else 0.6
G = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
d = pd.read_parquet('work/isobench/features.parquet'); d = d[~d.mid.str.contains('enveda', case=False)]
z = lambda v: (v - np.nanmean(v)) / (np.nanstd(v) or 1)
L, T = {}, {}
for mid, g in d.groupby('mid'):
    if g.truth.sum() != 1 or len(g) < 2: continue
    s = np.nan_to_num(z(g.glacier_ft2.values)) + np.nan_to_num(z(g.metfrag.values)) + 0.25 * np.nan_to_num(z(g['pop'].values))
    import os; o_ = os.environ.get('ORDER', 'mix')
    if o_ != 'mix': s = np.nan_to_num(z(g[o_].values))
    g = g.iloc[np.argsort(-s, kind='stable')]
    L[mid] = list(g.smiles)[:2]; T[mid] = int(np.argmax(g.truth.values)) + 1
SP = pickle.load(open('research/r1211/r6/iso_spec.pkl', 'rb'))
E = pd.read_parquet('research/r1211/r6/iso_edges.parquet'); E = E[E.w >= TAU]
MOL, FP = {}, {}
def mol(s):
    if s not in MOL: MOL[s] = Chem.MolFromSmiles(s); FP[s] = G.GetFingerprint(MOL[s]) if MOL[s] is not None else None
    return MOL[s]
def contains(x, y):
    mx, my = mol(x), mol(y)
    if mx is None or my is None: return False
    big, small = (mx, my) if mx.GetNumHeavyAtoms() >= my.GetNumHeavyAtoms() else (my, mx)
    return big.GetNumHeavyAtoms() > small.GetNumHeavyAtoms() and big.HasSubstructMatch(small)
def tani(x, y): mol(x); mol(y); return DataStructs.TanimotoSimilarity(FP[x], FP[y]) if FP[x] and FP[y] else 0.0
def dm(a, b):
    sh = set(SP.get(a, {})) & set(SP.get(b, {}))
    return min((abs(SP[a][k][2] - SP[b][k][2]) for k in sh), default=0.0)
def nbrs_from(edges):
    N = {}
    for a, b in edges:
        if a in L and b in L and dm(a, b) > 0.5: N.setdefault(a, []).append(b); N.setdefault(b, []).append(a)
    return N
def rules(N):
    f1, ft, fj = set(), set(), {}
    for a, nb in N.items():
        a1, a2 = L[a][:2]
        for b in nb:
            b1 = L[b][0]
            if contains(a2, b1) and not contains(a1, b1): f1.add(a)
            if tani(a2, b1) >= 0.6 and tani(a2, b1) > tani(a1, b1) + 0.2: ft.add(a)
            if a < b:
                P = [(i, j) for i in (0, 1) for j in (0, 1) if contains(L[a][i], L[b][j])]
                if len(P) == 1 and P[0] != (0, 0):
                    i, j = P[0]
                    if i == 1: fj.setdefault(a, True)
                    if j == 1: fj.setdefault(b, True)
    return f1, ft, set(fj)
def score(f):
    r = sum(T[m] == 2 for m in f); k = sum(T[m] == 1 for m in f); return dict(fires=len(f), resc=r, brk=k, gain=round(0.5 * (r - k), 2))
N = nbrs_from(zip(E.a, E.b)); out = {'tau': TAU, 'lists': len(L), 'lists_with_nbr': len(N), 'r1_right': sum(v == 1 for v in T.values()), 'r2_right': sum(v == 2 for v in T.values())}
f1, ft, fj = rules(N)
out['DER-1'], out['SIM-T'], out['DER-J'] = score(f1), score(ft), score(fj); out['overlap_DER1_SIMT'] = len(f1 & ft)
rng = np.random.default_rng(0); ids = list(N)
ad = {m: set(SP.get(m, {})) for m in L}; keys = [m for m in L if ad[m]]
sh = {'DER-1': [], 'SIM-T': [], 'DER-J': []}
for _ in range(200):                                           # shuffled-edge control: same degree per node, random partners sharing an adduct
    ed = []
    for a in ids:
        for _ in range(len(N[a]) // 2 + len(N[a]) % 2):
            for _ in range(50):
                b = keys[rng.integers(len(keys))]
                if b != a and ad[a] & ad[b] and dm(a, b) > 0.5: ed.append((a, b)); break
    r = rules(nbrs_from(ed))
    for k, f in zip(sh, r): sh[k].append(score(f)['gain'])
for k in sh: out[k]['shuffled_p95'] = round(float(np.quantile(sh[k], .95)), 2); out[k]['shuffled_mean'] = round(float(np.mean(sh[k])), 2)
tt = np.array(list(T.values()))
for k, f in (('DER-1', f1), ('SIM-T', ft), ('DER-J', fj)):
    jj = []
    for _ in range(2000):
        s = rng.choice(len(tt), len(f), replace=False); jj.append(0.5 * ((tt[s] == 2).sum() - (tt[s] == 1).sum()))
    out[k]['jitter_p95'] = round(float(np.quantile(jj, .95)), 2)
json.dump(out, open(f'research/r1211/r6/der_tau{TAU}.json', 'w'), indent=1); print(json.dumps(out, indent=1))
