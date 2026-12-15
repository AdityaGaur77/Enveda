"""BR_GATE part C: the two remaining numbers the report needs.

1) the cap tail's random-jitter control done properly: 6 moves (j=1) placed on 6
   randomly chosen eligible lists out of all 21 (2000 draws), vs the observed tail.
2) the weak / non-weak split of the R2 swap (the gate boundary the task asks
   about), so 'reach the weak lists' has a measured price.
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
rr1 = lambda t: 1.0 / t if t >= 1 else 0.0
def move1(t, j):
    if j is None or t == 0: return t
    k = j + 1
    return 1 if t == k else (t + 1 if t < k else t)

U = (D.lib < 0.825).values
J = [int(r.j2) if u and r.j2 == r.j2 and r.j2 is not None else None for r, u in zip(D.itertuples(), U)]
elig = [i for i in range(len(D)) if J[i] is not None]
dv = {i: rr1(move1(int(tr[i]), J[i])) - rr1(int(tr[i])) for i in elig}
order = sorted(elig, key=lambda i: -abs(D.marg[i]) if D.marg[i] == D.marg[i] else 1e9)
tail = order[15:]
obs = sum(dv[i] for i in tail)
rng = np.random.default_rng(1)
draws = [sum(dv[i] for i in rng.choice(elig, len(tail), replace=False)) for _ in range(5000)]
print(f'cap tail: {len(tail)} fires observed {obs:+.2f}; jitter over eligible pool '
      f'mean {np.mean(draws):+.2f} p95 {np.quantile(draws, .95):+.2f} '
      f'P(>=obs) {np.mean(np.array(draws) >= obs):.3f}')
b = [sum(dv[int(i)] for i in rng.choice(elig, 6, replace=False)) for _ in range(5000)]
print(f'  bootstrap of 6 from the 21 fires: mean {np.mean(b):+.2f} '
      f'CI[{np.quantile(b,.025):+.2f},{np.quantile(b,.975):+.2f}]')

print('\nR2 swap by stratum (lib<0.825), 2000-draw jitter:')
def rep(name, U):
    Js = [J[i] if U[i] else None for i in range(len(D))]
    net = sum(dv[i] for i in elig if U[i])
    nf = sum(1 for i in elig if U[i])
    idx = np.where(U)[0]
    if len(idx) == 0: return
    jit = []
    for _ in range(2000):
        pick = rng.choice(idx, nf, replace=False)
        jit.append(sum(dv[i] for i in pick if i in dv))
    resc = sum(1 for i in elig if U[i] and tr[i] == J[i] + 1)
    brk = sum(1 for i in elig if U[i] and tr[i] == 1)
    print(f'  {name:32s} lists {U.sum():3d} fires {nf:2d} resc {resc:2d} brk {brk} net {net:+5.2f} '
          f'jit mean {np.mean(jit):+.2f} p95 {np.quantile(jit,.95):+.2f} '
          + ('PASS' if net > np.quantile(jit, .95) else 'fail'))
wk = D.weak.values
rep('all lib<.825', U)
rep('weak (pos) lib<.825', U & wk)
rep('non-weak lib<.825', U & ~wk)
rep('weak, truth rank>=2 only', U & wk & (tr >= 2))
print('  weak: fires at truth rank 1 =', sum(1 for i in elig if U[i] and wk[i] and tr[i] == 1),
      '/', sum(1 for i in elig if U[i] and wk[i]))
