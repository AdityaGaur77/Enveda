"""BR_GATE part B: cap 15 -> 30 priced on the v69 leak-free bench (195 lists),
with a jitter control for the *added* fires and a fit/test split.

The real cell ranks arm-a fires by agreed margin and arm-b fires by fused margin,
then cuts at C2_CAP=15 and adds a [:15] tail. The bench has one margin column
(c2_m, the e160 fused margin), so the ranking here is a proxy: |c2_m| desc.
Everything else (eligible set, 4/4 rule, truth ranks, move) is the r3_rule code.
"""
import pickle, json
import numpy as np, pandas as pd
from pathlib import Path

W = Path('analysis/deepseek/work')
c = pd.read_parquet(W / 'web1208_v69_cands.parquet')
S = {x['qk']: x for x in pickle.load(open(W / 'web1208_v69_scores.pkl', 'rb'))['rows']}
F = pd.read_parquet(W / 'r13_fires.parquet').set_index('qk')
SC = ('v10', 'v9', 'cp', 'v11')

def z(v):
    v = np.asarray(v, float); ok = np.isfinite(v)
    v = np.where(ok, v, np.nanmean(v) if ok.any() else 0.); s = v.std()
    return (v - v.mean()) / s if s > 0 else v * 0

rows = []
for qk, g in c.groupby('qk'):
    if qk not in F.index: continue
    g = g.sort_values('final_rank'); L = list(g.smiles); x = S[qk]
    pos = {str(s): i for i, s in enumerate(x['smiles'])}
    try: o = [pos[s] for s in L]
    except KeyError: continue
    Z = np.array([z(np.asarray(x[a], float)[o]) for a in SC])
    beats = lambda j, i: bool((Z[:, j] > Z[:, i]).all())
    j2 = 1 if len(L) > 1 and beats(1, 0) else None
    f = F.loc[qk]
    rows.append(dict(qk=qk, trank=int(f.trank), lib=float(f.lib), weak=bool(f.pol == 'pos'),
                     has_mh=int(f.has_mh), half=str(f.half), marg=float(f.c2_m), j2=j2))

D = pd.DataFrame(rows).reset_index(drop=True)
tr = D.trank.values
rr = lambda t: np.where(t >= 1, 1 / np.maximum(t, 1), 0.)

def move1(t, j):
    if j is None or t == 0: return t
    k = j + 1
    return 1 if t == k else (t + 1 if t < k else t)

U = (D.lib < 0.825).values
J = [int(r.j2) if u and r.j2 == r.j2 and r.j2 is not None else None for r, u in zip(D.itertuples(), U)]
elig = [i for i in range(len(D)) if J[i] is not None]
order = sorted(elig, key=lambda i: -abs(D.marg[i]) if D.marg[i] == D.marg[i] else 1e9)
print(f'eligible {len(elig)}  fires with truth rank: '
      + ', '.join(f'{D.qk[i]}(t={tr[i]},m={D.marg[i]:+.2f},{D.half[i]})' for i in order))

rr1 = lambda t: 1.0 / t if t >= 1 else 0.0
dv_all = np.array([rr1(move1(int(tr[i]), J[i])) - rr1(int(tr[i])) if J[i] is not None else 0.0
                   for i in range(len(D))])
print('\nper-fire delta (ranked by |margin|):')
cum = 0.0
for n, i in enumerate(order, 1):
    cum += dv_all[i]
    print(f'  {n:2d} {D.qk[i]} trank={tr[i]:2d} j={J[i]} marg={D.marg[i]:+.3f} '
          f'fire_delta={dv_all[i]:+.3f} cum={cum:+.3f} half={D.half[i]}')

base15 = sum(dv_all[i] for i in order[:15])
print(f'\ntop15 net {base15:+.3f}   all {cum:+.3f}   added {cum - base15:+.3f}')

rng = np.random.default_rng(0)
add = order[15:]
pool = [i for i in elig if i not in order[:15]]
mix = [J[i] for i in add]
jit = []
for _ in range(2000):
    pick = rng.choice(pool, len(add), replace=False)
    jit.append(sum(dv_all[i] for i in pick))
print(f'added-6 jitter: mean {np.mean(jit):+.3f} p95 {np.quantile(jit, .95):+.3f} '
      f'P(jitter >= observed) = {np.mean(np.array(jit) >= cum - base15):.3f}')

print('\ncap curve with halves:')
out = {}
for K in (5, 10, 15, 20, 25, 30, 10**6):
    sel = set(order[:K])
    for h in ('fit', 'test', 'all'):
        idx = [i for i in range(len(D)) if (h == 'all' or D.half[i] == h)]
        v = sum(dv_all[i] for i in idx if i in sel)
        nb = sum(1 for i in idx if i in sel and tr[i] == 1)
        print(f'  cap {str(K if K < 10**6 else "all"):4s} {h:4s} net {v:+.2f}  (breaks {nb})')
        out.setdefault('cap', []).append(dict(cap=None if K >= 10**6 else K, half=h,
                                              net=round(v, 3), breaks=int(nb)))

# per-fire expectation if the cap is removed and the pool is not cherry-picked
pos = [dv_all[i] for i in order]
print(f'\nfire pool: n={len(pos)} rescues={sum(1 for v in pos if v > 0)} '
      f'breaks={sum(1 for v in pos if v < 0)} neutral={sum(1 for v in pos if v == 0)} '
      f'mean {np.mean(pos):+.3f}')
out['pool'] = dict(n=len(pos), rescues=int(sum(1 for v in pos if v > 0)),
                   breaks=int(sum(1 for v in pos if v < 0)), mean=round(float(np.mean(pos)), 3))
json.dump(out, open('analysis/deepseek/brg/price_cap.json', 'w'), indent=1)
print('saved price_cap.json')
