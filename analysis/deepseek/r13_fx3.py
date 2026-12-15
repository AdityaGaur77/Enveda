"""R13_FX step 3 final: pricing with exact CIs and variants.
Frozen rule (preregistered tie-break: fit-tie -> pipeline-consistent lib guard; pos-primary gates
demoted because the board already punished that direction on p531pos):
  swap rank1 <-> rank2 when V10,V9,CP,V11 ALL z-prefer rank-2 (margin>0), lib_max < 0.825.
Variants priced for the table; jitter controls per fire count; c2 comparisons; 3-cycle variant."""
import pickle, hashlib, json
from pathlib import Path
import numpy as np, pandas as pd

W = Path('analysis/deepseek/work')
D = pd.read_parquet(W / 'r13_fires.parquet')
N = len(D)
tr = D.trank.values.astype(float)
fit_m = (D.half == 'fit').values
tst_m = (D.half == 'test').values
base = np.where(tr >= 1, 1 / np.where(tr >= 1, tr, 1), 0.0)
tst_idx = np.where(tst_m)[0]

def mrr_of(t):
    t = np.asarray(t, float)
    return np.where(t >= 1, 1 / np.where(t >= 1, t, 1), 0.0)

def dvec(t_after):
    return mrr_of(t_after) - base

def swap12(t0, fire):
    t = t0.copy()
    idx = np.where(fire)[0]
    t[idx] = np.where(t0[idx] == 2, 1.0, np.where(t0[idx] == 1, 2.0, t0[idx]))
    return t

def cycle3(t0, fire):
    t = t0.copy()
    idx = np.where(fire)[0]
    for i in idx:
        if t0[i] == 1: t[i] = 3.0
        elif t0[i] == 2: t[i] = 1.0
        elif t0[i] == 3: t[i] = 2.0
    return t

def apply_pick(fire, jcol):
    t = tr.copy()
    for i in np.where(fire)[0]:
        j = int(D[jcol].iloc[i])
        if j < 0: continue
        if tr[i] == j + 1: t[i] = 1.0
        elif tr[i] == 1: t[i] = float(j + 1)
    return t

def price(fire, t_after, label):
    n = int(fire.sum())
    f = D[fire]
    resc = int((f.trank == 2).sum()); brk = int((f.trank == 1).sum())
    dv = dvec(t_after)
    rng = np.random.default_rng(0)
    boots = np.array([dv[rng.choice(tst_idx, len(tst_idx))].mean() for _ in range(200)])
    lo, hi = np.quantile(boots, [.025, .975])
    # jitter control: same fire count, random lists, same mechanical change (1<->2), 200 draws
    r = np.random.default_rng(7)
    jj = []
    for _ in range(200):
        idx = r.choice(N, n, replace=False)
        tt = tr.copy()
        tt[idx] = np.where(tr[idx] == 2, 1.0, np.where(tr[idx] == 1, 2.0, tr[idx]))
        jj.append(dvec(tt)[tst_idx].mean())
    p95 = float(np.quantile(jj, .95))
    print(f'{label:34s} fires {n:3d}  resc {resc:3d}  brk {brk:2d}  | all {dv.mean():+.5f}  fit {dv[fit_m].mean():+.5f}  '
          f'test {dv[tst_m].mean():+.5f}  CI[{lo:+.5f},{hi:+.5f}]  | jitter mean {np.mean(jj):+.5f} p95 {p95:+.5f}  lo>p95: {lo > p95}')
    return dict(label=label, n=n, rescues=resc, breaks=brk, all=float(dv.mean()), fit=float(dv[fit_m].mean()),
                test=float(dv[tst_m].mean()), ci=[float(lo), float(hi)],
                jitter_mean=float(np.mean(jj)), jitter_p95=p95, go_ci_above_p95=bool(lo > p95))

pos_prim = D.prim_ad.isin(['[M+H]+', '[M+NH4]+']).values
libg = (D.lib.values < 0.825)
m4 = D.m4.values > 0
m5 = D.m5.values > 0

print(f'base MRR {base.mean():.4f}, n {N}, fit {(~tst_m).sum()} / test {tst_m.sum()}')
rows = []
rows.append(price(m4, swap12(tr, m4), 'R* 4-neural, no gate'))
rows.append(price(m4 & libg, swap12(tr, m4 & libg), 'R* 4-neural + lib guard (FROZEN)'))
rows.append(price(m4 & pos_prim, swap12(tr, m4 & pos_prim), 'R* 4-neural + pos-primary'))
rows.append(price(m4 & libg & pos_prim, swap12(tr, m4 & libg & pos_prim), 'R* 4-neural + lib+pos'))
rows.append(price(m5, swap12(tr, m5), 'R* 5-with-san, no gate'))
rows.append(price(m5 & libg, swap12(tr, m5 & libg), 'R* 5-with-san + lib guard'))
rows.append(price(m4 & libg, cycle3(tr, m4 & libg), '3-cycle variant (lib guard)'))

# c2 comparisons
fire_c2 = (D.c2_m.values > 0)
t_c2 = apply_pick(fire_c2, 'c2_j')
dv = dvec(t_c2); rng = np.random.default_rng(0)
boots = np.array([dv[rng.choice(tst_idx, len(tst_idx))].mean() for _ in range(200)])
print(f'\nc2 pick, all fires ({int(fire_c2.sum())}):        all {dv.mean():+.5f}  fit {dv[fit_m].mean():+.5f}  test {dv[tst_m].mean():+.5f}  CI[{np.quantile(boots,.025):+.5f},{np.quantile(boots,.975):+.5f}]')
order = np.argsort(-np.where(fire_c2, D.c2_m.values, -np.inf))
fire_cap = np.zeros(N, bool); k = 0
for i in order:
    if not fire_c2[i]: break
    if D.lib.values[i] >= 0.825: continue
    fire_cap[i] = True; k += 1
    if k == 15: break
t_cap = apply_pick(fire_cap, 'c2_j')
dv = dvec(t_cap)
print(f'c2 shipped (cap15+guard, {int(fire_cap.sum())}):   all {dv.mean():+.5f}  test {dv[tst_m].mean():+.5f}')
t_same = apply_pick(m4 & libg, 'c2_j')
dv = dvec(t_same)
print(f'c2 pick on R* fire set ({int((m4 & libg).sum())}):      all {dv.mean():+.5f}  fit {dv[fit_m].mean():+.5f}  test {dv[tst_m].mean():+.5f}')
t_marg = swap12(t_cap, m4 & libg)
dv = dvec(t_marg)
print(f'marginal (c2cap then R*):          all {dv.mean():+.5f}  test {dv[tst_m].mean():+.5f}')

# fires dump for the report
fr = D[m4 & libg].copy()
fr['outcome'] = np.where(fr.trank == 2, 'RESCUE', np.where(fr.trank == 1, 'BREAK', 'noop(truth@' + fr.trank.astype(str) + ')'))
print('\nFROZEN fire list:')
print(fr[['qk', 'trank', 'outcome', 'lib', 'pol', 'prim_ad', 'n_spec', 'm4']].sort_values('outcome').to_string(index=False))

json.dump(dict(rows=rows,
               c2_all=dict(n=int(fire_c2.sum()), all=float(dvec(t_c2).mean()), fit=float(dvec(t_c2)[fit_m].mean()), test=float(dvec(t_c2)[tst_m].mean())),
               c2_cap=dict(n=int(fire_cap.sum()), all=float(dvec(t_cap).mean()), test=float(dvec(t_cap)[tst_m].mean())),
               c2_on_fires=dict(all=float(dvec(t_same).mean()), fit=float(dvec(t_same)[fit_m].mean()), test=float(dvec(t_same)[tst_m].mean())),
               marginal=dict(all=float(dvec(t_marg).mean()), test=float(dvec(t_marg)[tst_m].mean())),
               fires=[dict(qk=str(r.qk), trank=int(r.trank), outcome=r.outcome, lib=round(float(r.lib), 3),
                           pol=r.pol, prim_ad=r.prim_ad, n_spec=int(r.n_spec), m4=round(float(r.m4), 3))
                      for r in fr.itertuples()]),
          open(W / 'r13_price.json', 'w'), indent=1)
print('\nsaved', W / 'r13_price.json')
