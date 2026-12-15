"""BR_GATE part F: the one boundary that pays - the weak flag in cell 41's `sel`.
Independent recomputation + halves + jitter + bootstrap, so R3_FOR_MAIN probe 2
has a second opinion.  Also the same for the weak arm with cap 30.
"""
import pickle, numpy as np, pandas as pd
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
rng = np.random.default_rng(7)
def rep(name, sel, pool):
    net = sum(dv[i] for i in sel)
    r = sum(1 for i in sel if dv[i] > 0); k = sum(1 for i in sel if dv[i] < 0)
    nt = len(sel) - r - k
    jit = []
    for _ in range(2000):
        pick = rng.choice(pool, len(sel), replace=False)
        jit.append(sum(dv[int(i)] for i in pick))
    b = []
    for _ in range(2000):
        b.append(sum(dv[int(i)] for i in rng.choice(sel, len(sel), replace=True)))
    print(f'{name:36s} fires {len(sel):2d} resc {r} brk {k} neut {nt} net {net:+5.2f} '
          f'CI[{np.quantile(b,.025):+.2f},{np.quantile(b,.975):+.2f}] '
          f'jit mean {np.mean(jit):+.2f} p95 {np.quantile(jit,.95):+.2f} '
          + ('PASS' if net > np.quantile(jit, .95) else 'fail'))
    return net
A = [i for i in elig if D.has_mh[i] == 0]
Bnon = [i for i in elig if D.has_mh[i] == 1 and not D.weak[i]]
Bweak = [i for i in elig if D.has_mh[i] == 1 and D.weak[i]]
print(f'pools: a(blind) {len(A)}  b non-weak {len(Bnon)}  b weak {len(Bweak)}')
base = sorted(A, key=lambda i: -abs(D.marg[i])) + [i for i in sorted(Bnon, key=lambda i: -abs(D.marg[i]))[:15]]
print('--- current p531r2b (weak excluded from the b tail) ---')
rep('A + b-nonweak[:15]', base, elig)
for h in ('fit', 'test'):
    rep(f'  half={h}', [i for i in base if D.half[i] == h], [i for i in elig if D.half[i] == h])
print('--- probe: add weak 4/4 b fires, cap 30 ---')
add = [i for i in sorted(Bweak, key=lambda i: -abs(D.marg[i]))][:15]
new = base + add
print(f'  added weak fires: {[D.qk[i] + "(t" + str(tr[i]) + ")" for i in add]}')
rep('A + b-nonweak + b-weak[:15]', new, elig)
for h in ('fit', 'test'):
    rep(f'  half={h}', [i for i in new if D.half[i] == h], [i for i in elig if D.half[i] == h])
print(f'\nmarginal weak fires: {sum(dv[i] for i in add):+.2f} units, '
      f'{sum(1 for i in add if dv[i] > 0)} resc / {sum(1 for i in add if dv[i] < 0)} brk')
print('weak-pool truth ranks:', {int(t): sum(1 for i in Bweak if tr[i] == t) for t in sorted(set(tr[Bweak]))})
