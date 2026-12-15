"""T2/T5: bench_hard (2,932 molecules) — leader-formula correctness, formula ballot,
formula-by-mass selection, truth-vs-rival geometry, tani-to-leader.  Read-only."""
import pandas as pd, numpy as np, json

C = pd.read_parquet('work/hardbench/bench_hard.parquet',
                    columns=['mid','pid','eng_rank','is_truth','pop','formula','formula_match_DIAG',
                             'formula_lead','formula_share','mass_ppm','tani_leader','stratum'])
M = pd.read_parquet('work/hardbench/bench_hard_mols.parquet',
                    columns=['mid','n_window','truth_win_rank','ingest_lib'])
out = {}
def pc(x): return round(100.0*float(x), 2)
rng = np.random.default_rng(0)

lead = C[C.eng_rank == 1].merge(M[['mid','truth_win_rank']], on='mid')
print('molecules', C.mid.nunique(), 'leaders', len(lead))
print('\n=== leader formula correct by stratum')
for s, g in lead.groupby('stratum'):
    print(f'  {s}: n={len(g)} correct={pc(g.formula_match_DIAG.mean())}%')
print(f'  all: n={len(lead)} correct={pc(lead.formula_match_DIAG.mean())}%')
lead['rankb'] = pd.cut(lead.truth_win_rank, [0,1,3,5,25,60,1e9], labels=['1','2-3','4-5','6-25','26-60','>60'])
print('\nleader formula correct by truth rank:\n',
      lead.groupby('rankb', observed=True).formula_match_DIAG.agg(['size','mean']).to_string())

# ---- formula ballot within the list (truth row removed) + formula-by-mass
rows = []
for mid, g in C[C.is_truth == 0].groupby('mid', sort=False):
    tf = g.loc[g.formula_match_DIAG == 1, 'formula']
    truth_formula = tf.iloc[0] if len(tf) else None
    vc = g.groupby('formula').size().sort_values(ascending=False)
    fm = g.groupby('formula').mass_ppm.agg(lambda x: abs(x).min()).sort_values()
    led = lead[lead.mid == mid].iloc[0]
    r = dict(mid=mid, stratum=led.stratum, nform=len(vc), leader_wrong=int(led.formula_match_DIAG == 0),
             lead_ppm=abs(float(led.mass_ppm)))
    if truth_formula is None:
        r.update(in_list=False, rank=np.nan, mrank=np.nan, nmass=len(fm))
    else:
        r.update(in_list=truth_formula in vc.index,
                 rank=float(vc.index.get_loc(truth_formula)+1) if truth_formula in vc.index else np.nan,
                 mrank=float(fm.index.get_loc(truth_formula)+1) if truth_formula in fm.index else np.nan,
                 nmass=len(fm))
    rows.append(r)
F = pd.DataFrame(rows)
print('\n=== formula ballot (list, truth removed) vs formula-by-mass')
for s, g in F.groupby('stratum'):
    print(f'  {s}: n={len(g)} in_list={pc(g.in_list.mean())}% | by_count r1={pc((g["rank"]==1).mean())} '
          f'r<=2={pc((g["rank"]<=2).mean())} | by_mass r1={pc((g.mrank==1).mean())} r<=2={pc((g.mrank<=2).mean())}')
print(f'  ALL: in_list={pc(F.in_list.mean())}% | by_count r1={pc((F["rank"]==1).mean())} r<=2={pc((F["rank"]<=2).mean())}'
      f' | by_mass r1={pc((F.mrank==1).mean())} r<=2={pc((F.mrank<=2).mean())}')
top1_ctrl = np.mean([1.0/r for r in F.nform]); top2_ctrl = np.mean([min(2.0,r)/r for r in F.nform])
print(f'  RANDOM control (uniform formula order): r1={pc(top1_ctrl)}% r<=2={pc(top2_ctrl)}%')
sub = F[F.leader_wrong == 1]; sub2 = F[F.leader_wrong == 0]
for nm, g in (('leader_wrong', sub), ('leader_right', sub2)):
    print(f'  {nm}: n={len(g)} truth_formula_in_list={pc(g.in_list.mean())}% '
          f'by_count r1={pc((g["rank"]==1).mean())} r<=2={pc((g["rank"]<=2).mean())} '
          f'by_mass r1={pc((g.mrank==1).mean())} r<=2={pc((g.mrank<=2).mean())}')
# leader ppm when formula wrong vs right
for nm, g in (('wrong', lead[lead.formula_match_DIAG==0]), ('right', lead[lead.formula_match_DIAG==1])):
    print(f'  |ppm| of leader formula, {nm}: n={len(g)} p50={g.mass_ppm.abs().median():.2f} '
          f'p90={g.mass_ppm.abs().quantile(.9):.2f}')
# Does a ppm threshold on the leader identify formula doubt?  AUC
from itertools import product
y = (lead.formula_match_DIAG == 0).values.astype(int)
x = lead.mass_ppm.abs().values
auc = np.mean(rng.random((2000,len(y))) .T[...,None][:,:,0].T)  # placeholder
# exact AUC
pos = x[y==1]; neg = x[y==0]
auc = np.mean((pos[:,None] > neg[None,:]) + 0.5*(pos[:,None]==neg[None,:]))
print(f'  AUC(|leader ppm| -> leader formula wrong) = {auc:.3f}  (n_pos={len(pos)}, n_neg={len(neg)})')

# ---- T5: tani(truth,leader) vs tani(rival,leader)
tr = C[C.is_truth == 1][['mid','tani_leader','formula_match_DIAG','stratum']]
riv = C[C.is_truth == 0]
print('\n=== tani(candidate, leader)')
for s in ['np','tims']:
    a = tr[tr.stratum == s].tani_leader.values; b = riv[riv.stratum == s].tani_leader.values
    bb = b if len(b) <= 3000 else rng.choice(b, 3000, replace=False)
    auc = np.mean(a[:,None] > bb[None,:])
    print(f'  {s}: truth median {np.median(a):.3f} | rival median {np.median(b):.3f} | AUC {auc:.3f} (truth {len(a)}, rival {len(bb)})')
ident = lead.merge(tr[['mid','tani_leader']], on='mid', suffixes=('','_t'))
print('  (truth at rank 1 has tani_leader==1 by construction: check)',
      (ident[ident.truth_win_rank<=1].tani_leader_t > 0.99).mean())
miss = lead[lead.truth_win_rank > 25].mid
tm = tr[tr.mid.isin(miss)]
print(f'  miss pop (truth rank>25): n={len(tm)} tani_truth_to_leader p25={tm.tani_leader.quantile(.25):.3f} '
      f'p50={tm.tani_leader.median():.3f} p75={tm.tani_leader.quantile(.75):.3f}')
# AUC of tani_leader for truth vs rival, restricted to miss-population molecules
rv = riv[riv.mid.isin(miss)]
a = tm.tani_leader.values; b = rv.tani_leader.values
print(f'  AUC within miss pop: {np.mean(a[:,None] > b[None,:]):.3f} (n_truth {len(a)}, n_rival {len(b)})')
json.dump({k: float(v) if not isinstance(v, dict) else v for k, v in out.items()},
          open('analysis/deepseek/work/r10i_bench.json','w'), indent=1, default=float)
