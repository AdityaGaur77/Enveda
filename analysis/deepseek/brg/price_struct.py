"""BR_GATE part E: the cap priced under the REAL p531r2b selection structure.

cell 41 selects:  sel = fires['a'][:C2_CAP] + [x for x in fires['b'] if x.weak is False][:15]
with C2_CAP=15.  fires['a'] = ICE-blind eligible, fires['b'] = ICE-covered eligible.
Bench proxies: a = has_mh==0, b = has_mh==1, weak = pol=='pos' (the cell's weak flag).
So the cap only binds if one of those two pools exceeds 15.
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
A = [i for i in elig if D.has_mh[i] == 0]
B = [i for i in elig if D.has_mh[i] == 1 and not D.weak[i]]
print(f'a pool (blind) {len(A)} fires; b pool (covered, non-weak) {len(B)} fires')
def show(cap):
    a = sorted(A, key=lambda i: -abs(D.marg[i]) if D.marg[i] == D.marg[i] else 1e9)[:cap]
    b = sorted(B, key=lambda i: -abs(D.marg[i]) if D.marg[i] == D.marg[i] else 1e9)[:cap]
    sel = a + [i for i in b if i not in a]
    net = sum(dv[i] for i in sel)
    r = sum(1 for i in sel if dv[i] > 0); k = sum(1 for i in sel if dv[i] < 0)
    fith = sum(dv[i] for i in sel if D.half[i] == 'fit')
    tsth = sum(dv[i] for i in sel if D.half[i] == 'test')
    print(f'  C2_CAP={cap:3d} and b[:{cap:3d}]: total {len(sel)} fires  resc {r} brk {k} net {net:+5.2f}'
          f'  (fit {fith:+.2f} / test {tsth:+.2f})')
    return net
print('structured selection, cap 15 vs 30 vs open:')
n15 = show(15)
n30 = show(30)
nopen = show(10**6)
print(f'\ncap move 15 -> 30 : {n30 - n15:+.2f} bench units')
print(f'cap move 15 -> open: {nopen - n15:+.2f} bench units')
print('\nbreakdown of b pool by truth rank:',
      {int(t): sum(1 for i in B if tr[i] == t) for t in sorted(set(tr[B]))})
print('breakdown of a pool by truth rank:',
      {int(t): sum(1 for i in A if tr[i] == t) for t in sorted(set(tr[A]))})
