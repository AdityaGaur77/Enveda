"""BR_TRANS step 3: is the N1C transfer safe on same-formula (isomer/duplicate) links?

N1C blends a neighbour's top-5 into the list. For an ISOMER pair (same formula, |dm| < 0.5 Da) the two
truths are different structures, so promoting the neighbour's leader is anti-evidence. For a derivative
pair (|dm| > 0.5) it is the good case that DER/SIM live on.

Ablation of the N1C rerank itself (LAM .35, TAU .6, w^4, nbr top-5), one pass per edge subset:
  all links (= N1C as built) | derivative links only | same-formula links only
Control: 400 random subsets of the SAME SIZE as the tested subset, drawn from the same edge set, so the
  mass condition is compared with an arbitrary condition that keeps the edge count fixed.

Out: analysis/deepseek/work/bench_trans3.txt
"""
import json, pickle, numpy as np, pandas as pd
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
def dm(a, b):
    sh = set(SP.get(a, {})) & set(SP.get(b, {}))
    return min((abs(SP[a][k][2] - SP[b][k][2]) for k in sh), default=0.0)
E = pd.read_parquet('research/r1211/r6/iso_edges.parquet'); E = E[E.w >= 0.6]
edges = [(a, b, w) for a, b, w in zip(E.a, E.b, E.w) if a in L and b in L]
DM = np.array([dm(a, b) for a, b, w in edges])
print('edges', len(edges), '|dm|>0.5:', int((DM > 0.5).sum()), '|dm|<=0.5:', int((DM <= 0.5).sum()))
# neighbour lookup: node -> list of (other, w, edge index)
NBR = {}
for i, (a, b, w) in enumerate(edges):
    NBR.setdefault(a, []).append((b, w, i)); NBR.setdefault(b, []).append((a, w, i))
LAM = 0.35
def compute(mask):
    """N1C soft rerank using only edges with mask[i] True. Returns per-list rank of truth and gain."""
    Tn = dict(T0); moved = ch = 0
    for m, lst in L0.items():
        if m not in NBR: continue
        use = [(o, w) for (o, w, i) in NBR[m] if mask[i]]
        if not use: continue
        base = -np.log(np.arange(1, len(lst) + 1)); N = np.zeros(len(lst))
        for o, w in use:
            lb = L0[o][:5]; p = 1 / np.arange(1, len(lb) + 1); p = p / p.sum()
            for ii, c in enumerate(lst):
                N[ii] += (w ** 4) * sum(pp * tani(c, j) for j, pp in zip(lb, p))
        sc = np.nan_to_num(z(base)) + LAM * np.nan_to_num(z(N))
        oo = np.argsort(-sc, kind='stable'); nl = [lst[i] for i in oo]
        if nl != lst:
            moved += 1; ch += nl[0] != lst[0]
            Tn[m] = (nl.index(lst[T0[m] - 1]) + 1) if T0[m] else 0
    rr = lambda t: 1 / t if t else 0
    return dict(gain=round(0.5 * sum(rr(Tn[m]) - rr(T0[m]) for m in Tn), 2), moved=moved,
                top1_changed=ch, r1=sum(v == 1 for v in Tn.values()), r2=sum(v == 2 for v in Tn.values()))

allm = np.ones(len(edges), bool)
print('\nN1C all links          ', compute(allm))
print('N1C derivative only    ', compute(DM > 0.5))
print('N1C same-formula only  ', compute(DM <= 0.5))
print('N1C |dm| <= 0.02 only  ', compute(DM <= 0.02))

rng = np.random.default_rng(5)
for tag, mask in (('derivative', DM > 0.5), ('same-formula', DM <= 0.5)):
    n = int(mask.sum())
    ctrl = []
    for _ in range(200):
        rm = np.zeros(len(edges), bool); rm[rng.choice(len(edges), n, replace=False)] = True
        ctrl.append(compute(rm)['gain'])
    ctrl = np.array(ctrl)
    print('  [%s] n=%d observed %.2f | random same-size subsets mean %.2f p95 %.2f' %
          (tag, n, compute(mask)['gain'], ctrl.mean(), np.quantile(ctrl, .95)))
