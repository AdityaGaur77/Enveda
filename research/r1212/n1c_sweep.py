"""B task 1: N1C knob sweep (TAU, LAM) on the R6 linked non-example bench (1,236 isobench lists, research/r1211/r6).
N1C model = research/r1211/r6/der2.py (cell_15 soft rerank: base -ln rank, neighbour top-5 Tanimoto, weight w^4, lib=0).
Gain = MRR units vs NO N1C (sum of reciprocal-rank change). Delta = vs the shipped (TAU .6, LAM .35).
Controls: shuffled edges (same degree, random partner sharing an adduct; 30 draws per knob) and md5 halves.
3 stand-in orders (ORDER env in der.py: mix / glacier_ft2 / metfrag). Out: research/r1212/n1c_sweep.json"""
import json, os, sys, hashlib, numpy as np, pandas as pd
ORD = sys.argv[1] if len(sys.argv) > 1 else 'mix'
os.environ['ORDER'] = ORD; sys.argv = [sys.argv[0], '0.5']          # load edges >= .5, filter per TAU below
src = open('research/r1211/r6/der.py', encoding='utf8').read()
pre = src.split("N = nbrs_from(zip(E.a, E.b))")[0].replace("L[mid] = list(g.smiles)[:2]; T[mid] = int(np.argmax(g.truth.values)) + 1",
      "L[mid] = list(g.smiles)[:25]; T[mid] = int(np.argmax(g.truth.values[:25])) + 1 if g.truth.values[:25].any() else 0")
exec(pre)
Z = lambda v: (v - v.mean()) / (v.std() + 1e-9); rr = lambda t: 1 / t if t else 0
L0 = {m: list(v) for m, v in L.items()}; T0 = dict(T); TR = {m: (L0[m][T0[m] - 1] if T0[m] else None) for m in L0}
hv = lambda m: int(hashlib.md5(m.encode()).hexdigest(), 16) % 2
def n1c(edges, tau, lam):
    NB = {}
    for a, b, w in edges:
        if w >= tau and a in L0 and b in L0: NB.setdefault(a, []).append((b, w)); NB.setdefault(b, []).append((a, w))
    g = np.zeros(2); t1 = ch = 0
    for m, nbs in NB.items():
        lst = L0[m]
        if len(lst) < 2: continue
        base = -np.log(np.arange(1, len(lst) + 1)); N = np.zeros(len(lst))
        for b, w in nbs:
            lb = L0[b][:5]; p = 1 / np.arange(1, len(lb) + 1); p = p / p.sum()
            for i, c in enumerate(lst): N[i] += (w ** 4) * sum(pp * tani(c, j) for j, pp in zip(lb, p))
        nl = [lst[i] for i in np.argsort(-(Z(base) + lam * Z(N)), kind='stable')]
        if nl[0] != lst[0]:
            t1 += 1; ch += (nl[0] == TR[m]) - (lst[0] == TR[m])
        g[hv(m)] += (rr(nl.index(TR[m]) + 1) if TR[m] else 0) - rr(T0[m])
    return dict(gain=round(g.sum(), 2), halves=[round(x, 2) for x in g], r1_changed=t1, r1_net=int(ch), linked=len(NB))
E = pd.read_parquet('research/r1211/r6/iso_edges.parquet'); EDG = list(zip(E.a, E.b, E.w))
ad = {m: set(SP.get(m, {})) for m in L}; keys = [m for m in L if ad[m]]; rng = np.random.default_rng(0)
def shuffled():
    out = []
    for a, b, w in EDG:
        for _ in range(50):
            c = keys[rng.integers(len(keys))]
            if c != a and ad.get(a, set()) & ad[c]: out.append((a, c, w)); break
    return out
SH = [shuffled() for _ in range(30)]
res = {}
for tau in (0.5, 0.55, 0.6, 0.65, 0.7):
    for lam in (0.2, 0.35, 0.5, 0.7):
        r = n1c(EDG, tau, lam); s = [n1c(e, tau, lam)['gain'] for e in SH]
        r['shuf_mean'], r['shuf_p95'] = round(float(np.mean(s)), 2), round(float(np.quantile(s, .95)), 2)
        res[f'{tau}/{lam}'] = r; print(ORD, tau, lam, r, flush=True)
json.dump(res, open(f'research/r1212/n1c_sweep_{ORD}.json', 'w'), indent=1)
