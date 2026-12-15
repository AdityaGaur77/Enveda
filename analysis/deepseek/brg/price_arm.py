"""BR_GATE part D: test the stated reason for the low cap ('covered-list leaders are
right more often') on the bench: accuracy of the 4/4 R2 swap split by ICE coverage
proxy has_mh, and by arm-like group.  Also the same split for the cap tail."""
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
                     has_mh=int(f.has_mh), half=str(f.half), marg=float(f.c2_m), j2=j2,
                     m4=float(f.m4), ice=bool(f.ice_cov)))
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
print('R2 fires (lib<.825, n=21) by group:')
for nm, m in (('has_mh=1 (ICE-covered, arm b)', D.has_mh == 1),
              ('has_mh=0 (ICE-blind, arm a)', D.has_mh == 0),
              ('weak', D.weak), ('non-weak', ~D.weak), ('ice_cov', D.ice)):
    idx = [i for i in elig if m[i]]
    if not idx: print(f'  {nm:32s} none'); continue
    r = sum(1 for i in idx if dv[i] > 0); b = sum(1 for i in idx if dv[i] < 0)
    print(f'  {nm:32s} fires {len(idx):2d} resc {r:2d} brk {b} neut {len(idx)-r-b} net {sum(dv[i] for i in idx):+5.2f}')
print()
print('per-fire accuracy, covered vs blind:')
for nm, m in (('covered', D.has_mh == 1), ('blind', D.has_mh == 0)):
    idx = [i for i in elig if m[i]]
    r = sum(1 for i in idx if dv[i] > 0); b = sum(1 for i in idx if dv[i] < 0)
    print(f'  {nm:8s} n={len(idx):2d} rescue rate {r/len(idx):.2f} break rate {b/len(idx):.2f}')
