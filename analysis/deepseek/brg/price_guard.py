"""BR_GATE: what each gate boundary is worth on the v69 leak-free bench (195 lists).

Reproduces the R2 4/4 swap exactly as research/r1211/r3_rule.py does, then:
  A) lib guard sweep 0.825 -> 0.85 / 0.875 / 0.90 / 0.925 / 0.95 / 1.0
     (whole set + the incremental band [0.825, g)), jitter = random lists, same
     fire count and same move mix, 2000 draws; CI = bootstrap over eligible lists.
  B) cap sweep: fires ranked by margin desc, top-K for K in 5..all.
  C) stratum mass: sum(1/r) by truth-rank bucket, weak vs non-weak, so the
     'reach the weak lists' gates have a hard upside ceiling.
Writes analysis/deepseek/brg/price_guard.txt and .json.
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
    if qk not in F.index:
        continue
    g = g.sort_values('final_rank'); L = list(g.smiles); x = S[qk]
    pos = {str(s): i for i, s in enumerate(x['smiles'])}
    try:
        o = [pos[s] for s in L]
    except KeyError:
        continue
    Z = np.array([z(np.asarray(x[a], float)[o]) for a in SC])
    beats = lambda j, i: bool((Z[:, j] > Z[:, i]).all())
    j2 = 1 if len(L) > 1 and beats(1, 0) else None
    j3 = 2 if len(L) > 2 and beats(2, 0) and beats(2, 1) else None
    f = F.loc[qk]
    rows.append(dict(qk=qk, trank=int(f.trank), lib=float(f.lib), weak=bool(f.pol == 'pos'),
                     has_mh=int(f.has_mh), half=str(f.half), marg=float(f.c2_m),
                     j2=j2, j3=j3))

D = pd.DataFrame(rows).reset_index(drop=True)
tr = D.trank.values
rr = lambda t: np.where(t >= 1, 1 / np.maximum(t, 1), 0.)

def move(t, J):
    t = t.copy()
    for i, jj in enumerate(J):
        if jj is None or t[i] == 0:
            continue
        k = jj + 1
        if t[i] == k: t[i] = 1
        elif t[i] < k: t[i] += 1
    return t

rng = np.random.default_rng(0)
out = {}

def rep(name, U, rule, detail=False):
    J = [rule(r) if u else None for r, u in zip(D.itertuples(), U)]
    fire = np.array([j is not None for j in J])
    dv = rr(move(tr, J)) - rr(tr)
    idx = np.where(U)[0]
    mix = [j for j in J if j is not None]
    jit = []
    for _ in range(2000):
        JJ = [None] * len(tr)
        for i, j in zip(rng.choice(idx, fire.sum(), replace=False), mix):
            JJ[i] = j
        jit.append((rr(move(tr, JJ)) - rr(tr)).sum())
    b = [dv[rng.choice(idx, len(idx))].sum() for _ in range(2000)]
    resc = sum(1 for j, t in zip(J, tr) if j is not None and t == j + 1)
    brk = sum(1 for j, t in zip(J, tr) if j is not None and t == 1)
    rec = dict(arm=name, lists=int(U.sum()), fires=int(fire.sum()), resc=int(resc), brk=int(brk),
               net=round(float(dv.sum()), 3),
               ci=[round(float(np.quantile(b, .025)), 3), round(float(np.quantile(b, .975)), 3)],
               jit_mean=round(float(np.mean(jit)), 3), jit_p95=round(float(np.quantile(jit, .95)), 3),
               beats_jitter=bool(dv.sum() > np.quantile(jit, .95)))
    print(f"{name:40s} lists {U.sum():3d} fires {fire.sum():2d} resc {resc:2d} brk {brk:2d} "
          f"net {dv.sum():+6.2f} CI[{rec['ci'][0]:+.2f},{rec['ci'][1]:+.2f}] "
          f"jit {np.mean(jit):+.2f} p95 {np.quantile(jit, .95):+.2f}"
          + ('  PASS' if rec['beats_jitter'] else '  fail'))
    out.setdefault('arms', []).append(rec)
    if detail:
        o2 = []
        for i in idx:
            t = tr[i]; j = J[i]
            if j is None: continue
            o2.append(dict(qk=D.qk[i], lib=round(D.lib[i], 3), trank=int(t), j=int(j),
                           before=round(float(rr(np.array([t]))[0]), 3),
                           after=round(float(rr(move(np.array([t]), [j]))[0]), 3), half=D.half[i]))
        out.setdefault('detail_' + name, o2)
    return rec

nn = lambda v: None if v is None or v != v else int(v)
R2 = lambda r: nn(r.j2)

low = (D.lib < 0.825).values
wk = D.weak.values
print('=== A. lib guard sweep (R2 4/4 swap) ===')
for g in (0.825, 0.85, 0.875, 0.90, 0.925, 0.95, 1.001):
    U = (D.lib < g).values
    rep(f'guard<{g:.3f} all', U, R2)
for g in (0.85, 0.875, 0.90, 0.925, 0.95, 1.001):
    U = ((D.lib >= 0.825) & (D.lib < g)).values
    if U.sum():
        rep(f'band[0.825,{g:.3f})', U, R2, detail=True)

print()
print('=== A2. halves at each guard (fit frozen / test report) ===')
for g in (0.825, 0.90, 1.001):
    U = (D.lib < g).values
    for h in ('fit', 'test'):
        rep(f'guard<{g:.3f} half={h}', U & (D.half == h).values, R2)

print()
print('=== A3. the band [0.825,0.90) lists, listed ===')
U = ((D.lib >= 0.825) & (D.lib < 0.90)).values
for i in np.where(U)[0]:
    print(f'  {D.qk[i]} lib={D.lib[i]:.3f} trank={tr[i]} j2={D.j2[i]} marg={D.marg[i]:+.3f} half={D.half[i]}')
print(f'  band n={U.sum()}  truth@1={int(((tr==1)&U).sum())}  truth@2-25={int((((tr>=2)&(tr<=25))&U).sum())}  absent={int(((tr==0)&U).sum())}')

print()
print('=== B. cap sweep at guard 0.825 (fires ranked by |c2_m| desc) ===')
U = low.copy()
J = [R2(r) if u else None for r, u in zip(D.itertuples(), U)]
elig = [i for i in range(len(D)) if J[i] is not None]
order = sorted(elig, key=lambda i: -abs(D.marg[i]))
print(f'eligible lists {len(elig)}; margin order: ' + ', '.join(f'{D.qk[i]}:{D.marg[i]:+.2f}' for i in order[:40]))
for K in (5, 10, 15, 20, 25, 30, 40, 60, 10**6):
    keep = set(order[:K])
    JK = [J[i] if i in keep else None for i in range(len(D))]
    dv = rr(move(tr, JK)) - rr(tr)
    resc = sum(1 for i in range(len(D)) if JK[i] is not None and tr[i] == JK[i] + 1)
    brk = sum(1 for i in range(len(D)) if JK[i] is not None and tr[i] == 1)
    tab = dict(cap=K if K < 10**6 else None, changed=int(sum(j is not None for j in JK)),
               resc=resc, brk=brk, net=round(float(dv.sum()), 3))
    print(f"  cap {str(K):7s} changed {tab['changed']:2d} resc {resc:2d} brk {brk:2d} net {dv.sum():+6.2f}")
    out.setdefault('cap', []).append(tab)

print()
print('=== C. stratum mass: sum(1/r) by truth bucket, weak vs non-weak (guard .825, pos-only weak) ===')
def mass(U):
    r = tr[U]
    return dict(n=int(U.sum()),
                at1=round(float(np.sum(1 / np.maximum(r[r == 1], 1))), 2),
                at2_5=round(float(np.sum(1 / np.maximum(r[(r >= 2) & (r <= 5)], 1))), 2),
                at6_25=round(float(np.sum(1 / np.maximum(r[(r >= 6) & (r <= 25)], 1))), 2),
                absent=int((r == 0).sum()))
for nm, U in (('weak (lib<.825,pos)', low & wk), ('non-weak (lib<.825)', low & ~wk),
              ('lib>=.825 (guard-excluded)', (D.lib >= 0.825).values), ('all', np.ones(len(D), bool))):
    m = mass(U); print(f'  {nm:28s} n={m["n"]:3d} @r1={m["at1"]:6.2f} @r2-5={m["at2_5"]:6.2f} '
                      f'@r6-25={m["at6_25"]:6.2f} absent={m["absent"]:3d}')
    out.setdefault('mass', []).append(dict(stratum=nm, **m))

print()
print('=== D. weak lists: proxy for what a weak-reaching gate can win ===')
print('  truth rank counts', pd.Series(tr).value_counts().sort_index().to_dict())
print('  weak rank counts ', pd.Series(tr[low & wk]).value_counts().sort_index().to_dict())
print('  nonweak rank cnt ', pd.Series(tr[low & ~wk]).value_counts().sort_index().to_dict())
qi = np.where(low & wk)[0]
out['weak_ranks'] = {int(k): int(v) for k, v in pd.Series(tr[low & wk]).value_counts().items()}
out['nonweak_ranks'] = {int(k): int(v) for k, v in pd.Series(tr[low & ~wk]).value_counts().items()}

json.dump(out, open('analysis/deepseek/brg/price_guard.json', 'w'), indent=1)
print('\nsaved price_guard.json')
