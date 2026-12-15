"""R6 DER after N1C: apply the cell_15 N1C soft network rerank (LAM .35, TAU .6, base -ln rank, nbr top-5 Tanimoto,
weight w^4, lib=0) to the 25-deep stand-in lists first, then price DER-1 / SIM-T / union on the post-N1C lists.
Same controls as der.py (jitter, shuffled edges). Out: research/r1211/r6/der2.json"""
import json, numpy as np, pandas as pd, sys
import os; sys.argv = [sys.argv[0], os.environ.get('TAU', '0.6')]
src = open('research/r1211/r6/der.py', encoding='utf8').read()
pre = src.split("N = nbrs_from(zip(E.a, E.b))")[0].replace("L[mid] = list(g.smiles)[:2]; T[mid] = int(np.argmax(g.truth.values)) + 1",
      "L[mid] = list(g.smiles)[:25]; T[mid] = int(np.argmax(g.truth.values[:25])) + 1 if g.truth.values[:25].any() else 0")
exec(pre)
LAM = 0.35; Z = lambda v: (v - v.mean()) / (v.std() + 1e-9)
NB = {}
for a, b, w in zip(E.a, E.b, E.w):
    if a in L and b in L: NB.setdefault(a, []).append((b, w)); NB.setdefault(b, []).append((a, w))
L0 = {m: list(v) for m, v in L.items()}; T0 = dict(T); moved = 0; t1 = 0
for m, lst in L0.items():
    if m not in NB or len(lst) < 2: continue
    base = -np.log(np.arange(1, len(lst) + 1)); N = np.zeros(len(lst))
    for b, w in NB[m]:
        lb = L0[b][:5]; p = 1 / np.arange(1, len(lb) + 1); p = p / p.sum()
        for i, c in enumerate(lst): N[i] += (w ** 4) * sum(pp * tani(c, j) for j, pp in zip(lb, p))
    o = np.argsort(-(Z(base) + LAM * Z(N)), kind='stable'); nl = [lst[i] for i in o]
    if nl != lst:
        moved += 1; t1 += nl[0] != lst[0]
        L[m] = nl; T[m] = (nl.index(lst[T0[m] - 1]) + 1) if T0[m] else 0
rr = lambda t: 1 / t if t else 0
out = {'n1c_moved': moved, 'n1c_top1_changed': t1, 'n1c_gain_units': round(sum(rr(T[m]) - rr(T0[m]) for m in L), 2),
       'r1_right_after': sum(v == 1 for v in T.values()), 'r2_right_after': sum(v == 2 for v in T.values())}
N = nbrs_from(zip(E.a, E.b)); f1, ft, fj = rules(N)
out['DER-1'], out['SIM-T'], out['UNION'] = score(f1), score(ft), score(f1 | ft); out['overlap'] = len(f1 & ft)
rng = np.random.default_rng(1); ids = list(N); ad = {m: set(SP.get(m, {})) for m in L}; keys = [m for m in L if ad[m]]
sh = {'DER-1': [], 'SIM-T': [], 'UNION': []}
for _ in range(200):
    ed = []
    for a in ids:
        for _ in range(len(N[a]) // 2 + len(N[a]) % 2):
            for _ in range(50):
                b = keys[rng.integers(len(keys))]
                if b != a and ad[a] & ad[b] and dm(a, b) > 0.5: ed.append((a, b)); break
    r1, rt, _ = rules(nbrs_from(ed))
    for k, f in zip(sh, (r1, rt, r1 | rt)): sh[k].append(score(f)['gain'])
tt = np.array([T[m] for m in L])
for k, f in (('DER-1', f1), ('SIM-T', ft), ('UNION', f1 | ft)):
    out[k]['shuffled_p95'] = round(float(np.quantile(sh[k], .95)), 2)
    jj = [0.5 * ((tt[s] == 2).sum() - (tt[s] == 1).sum()) for s in (rng.choice(len(tt), len(f), replace=False) for _ in range(2000))]
    out[k]['jitter_p95'] = round(float(np.quantile(jj, .95)), 2)
import hashlib
hv = lambda m: int(hashlib.md5(m.encode()).hexdigest(), 16) % 2
for k, f in (('DER-1', f1), ('SIM-T', ft), ('UNION', f1 | ft)):
    out[k]['halves'] = [score({m for m in f if hv(m) == h})['gain'] for h in (0, 1)]
out['fired_union'] = sorted(f1 | ft)
json.dump(out, open(f'research/r1211/r6/der2_tau{TAU}.json', 'w'), indent=1); print(json.dumps(out, indent=1))
