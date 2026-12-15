"""R13_FX verification: e160-blind z-sum pick on the FROZEN (lib-guard) fire set; exact c2-pick breakdown."""
import pickle, json
from pathlib import Path
import numpy as np, pandas as pd

W = Path('analysis/deepseek/work')
D = pd.read_parquet(W / 'r13_fires.parquet')
N = len(D)
tr = D.trank.values.astype(float)
fit_m = (D.half == 'fit').values
tst_m = ~fit_m
base = np.where(tr >= 1, 1 / np.where(tr >= 1, tr, 1), 0.0)
libg = (D.lib.values < 0.825)
fire = (D.m4.values > 0) & libg

def mrr_of(t):
    return np.where(t >= 1, 1 / np.where(t >= 1, t, 1), 0.0)

def apply_pick(f, jcol):
    t = tr.copy(); resc = brk = other = 0
    for i in np.where(f)[0]:
        j = int(D[jcol].iloc[i])
        if j < 0: continue
        if tr[i] == j + 1: t[i] = 1.0; resc += 1
        elif tr[i] == 1: t[i] = float(j + 1); brk += 1
        else: other += 1
    return t, resc, brk, other

# c2 pick breakdown on all 80 fires
f2 = (D.c2_m.values > 0)
t2, r2, b2, o2 = apply_pick(f2, 'c2_j')
print(f'c2 pick all fires {int(f2.sum())}: rescues {r2} breaks {b2} other {o2}  dMRR {(mrr_of(t2)-base).mean():+.5f}  '
      f'fit {(mrr_of(t2)-base)[fit_m].mean():+.5f}  test {(mrr_of(t2)-base)[tst_m].mean():+.5f}')
deep = np.abs((mrr_of(t2) - base))[f2 & (tr > 1) & (tr != D.c2_j.values + 1)].sum()
print(f'  mean demotion depth of broken leaders: 1 -> rank {D.c2_j.values[f2 & (tr == 1)].mean() + 1:.1f}')

# e160-blind z-sum argmax challenger on the FROZEN fire set
S = {x['qk']: x for x in pickle.load(open(W / 'web1208_v69_scores.pkl', 'rb'))['rows']}
c = pd.read_parquet(W / 'web1208_v69_cands.parquet')
def zz(v):
    v = np.asarray(v, float); ok = np.isfinite(v)
    v = np.where(ok, v, np.nanmean(v) if ok.any() else 0.0); s = v.std()
    return (v - v.mean()) / s if s > 0 else v * 0
zsum_pick = {}
for qk, g in c.groupby('qk'):
    if qk not in S: continue
    g = g.sort_values('final_rank')
    L = list(g.smiles); x = S[qk]
    pos = {str(s_): i for i, s_ in enumerate(x['smiles'])}
    try:
        o = [pos[s_] for s_ in L]
    except KeyError:
        continue
    Zv = {a: zz(np.asarray(x[a], float)[o]) for a in ('v10', 'v9', 'cp', 'v11')}
    zs = .48 * Zv['v10'] + .22 * Zv['v9'] + .16 * Zv['cp'] + .14 * Zv['v11']
    zsum_pick[qk] = int(np.argmax(np.where(np.arange(len(L)) > 0, zs, -np.inf)))
D['zsum_j'] = D.qk.map(zsum_pick)
t3, r3, b3, o3 = apply_pick(fire, 'zsum_j')
print(f'\ne160-blind zsum-argmax pick on FROZEN fires ({int(fire.sum())}): rescues {r3} breaks {b3} other {o3}  '
      f'dMRR all {(mrr_of(t3)-base).mean():+.5f}  fit {(mrr_of(t3)-base)[fit_m].mean():+.5f}  test {(mrr_of(t3)-base)[tst_m].mean():+.5f}')

# rank-2 swap on frozen set for the same-footing comparison
t4 = tr.copy()
idx = np.where(fire)[0]
t4[idx] = np.where(tr[idx] == 2, 1.0, np.where(tr[idx] == 1, 2.0, tr[idx]))
print(f'rank-2 swap on FROZEN fires:                dMRR all {(mrr_of(t4)-base).mean():+.5f}')

pj = json.load(open(W / 'r13_price.json'))
pj['zsum_frozen'] = dict(n=int(fire.sum()), rescues=int(r3), breaks=int(b3), others=int(o3),
                         all=float((mrr_of(t3) - base).mean()), fit=float((mrr_of(t3) - base)[fit_m].mean()),
                         test=float((mrr_of(t3) - base)[tst_m].mean()))
pj['c2_breakdown'] = dict(n=int(f2.sum()), rescues=int(r2), breaks=int(b2), others=int(o2),
                          mean_leader_demoted_to_rank=float(D.c2_j.values[f2 & (tr == 1)].mean() + 1))
json.dump(pj, open(W / 'r13_price.json', 'w'), indent=1)
print('\nupdated r13_price.json')
