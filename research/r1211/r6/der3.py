"""R6 DER-deep: after N1C (as der2), promote a candidate from ranks 3..K when it is the only one in ranks 1..K that is
an additive-edit partner (substructure containment) of a linked molecule's rank 1. Variants: to rank 1, to rank 2.
Exact MRR deltas; shuffled-link control (200). Out: research/r1211/r6/der3.json"""
import json, numpy as np, sys, os
os.environ.setdefault('TAU', '0.6')
src = open('research/r1211/r6/der2.py', encoding='utf8').read().split("N = nbrs_from(zip(E.a, E.b)); f1, ft, fj = rules(N)")[0]
exec(src)
KD = 10
def deep(N):
    P = {}
    for a, nb in N.items():
        lst = L[a][:KD]
        for b in nb:
            b1 = L[b][0]; hit = [k for k, c in enumerate(lst) if contains(c, b1)]
            if len(hit) == 1 and hit[0] >= 2: P[a] = hit[0]; break
    return P
def gain(P, to):
    g = 0.0; r = k = 0
    for a, p in P.items():
        t = T[a]
        if not t: continue
        new = to if t == p + 1 else (t + 1 if to <= t < p + 1 else t)
        d = 1 / new - 1 / t; g += d; r += d > 0; k += d < 0
    return round(g, 2), r, k
N = nbrs_from(zip(E.a, E.b)); P = deep(N); out = {'fires': len(P)}
for to in (1, 2): out[f'to_rank{to}'] = gain(P, to)
rng = np.random.default_rng(2); ids = list(N); ad = {m: set(SP.get(m, {})) for m in L}; keys = [m for m in L if ad[m]]
sh = {1: [], 2: []}
for _ in range(200):
    ed = []
    for a in ids:
        for _ in range(len(N[a]) // 2 + len(N[a]) % 2):
            for _ in range(50):
                b = keys[rng.integers(len(keys))]
                if b != a and ad[a] & ad[b] and dm(a, b) > 0.5: ed.append((a, b)); break
    Q = deep(nbrs_from(ed))
    for to in (1, 2): sh[to].append(gain(Q, to)[0])
for to in (1, 2): out[f'shuffled_p95_to{to}'] = round(float(np.quantile(sh[to], .95)), 2)
out['truth_rank_of_fires'] = sorted(T[a] for a in P)
json.dump(out, open('research/r1211/r6/der3.json', 'w'), indent=1); print(json.dumps(out))
