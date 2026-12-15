"""Q2 on the judge (secondary): 4/4 unanimity challenger-vs-leader outcomes on the shipped lists."""
import math, os, sys
import numpy as np
import pandas as pd

OUT = os.path.dirname(os.path.abspath(__file__))
pairs = pd.read_parquet(os.path.join(OUT, 'pairs_judge.parquet'))
mols = pd.read_parquet(os.path.join(OUT, 'mols_judge.parquet'))
q = pairs[pairs.n_agree == 4].copy()
q = q[np.isfinite(q.margin44)]
q = q.sort_values(['mid', 'margin44', 'fused', 'rank'], ascending=[True, False, False, True])
pick = q.groupby('mid', as_index=False).first()
mm = mols.set_index('mid')
pick['leader_truth'] = pick.mid.map(mm.leader_truth)
pick['has_gl'] = pick.mid.map(mm.has_gl)
pick['has_ice'] = pick.mid.map(mm.has_ice)
pick['lib_max'] = pick.mid.map(mm.lib_max)
pick['half'] = pick.mid.map(mm.half)
print('judge mols scored:', len(mols), '| mols with a 4/4 pair:', len(pick))
print('pick outcomes: chal_truth', int(pick.chal_is_truth.sum()), '| leader_truth', int(pick.leader_truth.sum()),
      '| neither', int((~pick.chal_is_truth & ~pick.leader_is_truth).sum()))
print('\nby coverage (gl):')
for v, g in pick.groupby('has_gl'):
    print(f'  has_gl={v}: n={len(g)} chal_truth={int(g.chal_is_truth.sum())} leader_truth={int(g.leader_truth.sum())}')
print('\nby ice presence:')
for v, g in pick.groupby('has_ice'):
    print(f'  has_ice={v}: n={len(g)} chal_truth={int(g.chal_is_truth.sum())} leader_truth={int(g.leader_truth.sum())}')
print('\nby lib_max bucket:')
for v, g in pick.groupby(np.where(pick.lib_max < 0.825, '<0.825', '>=0.825')):
    print(f'  lib {v}: n={len(g)} chal_truth={int(g.chal_is_truth.sum())} leader_truth={int(g.leader_truth.sum())}')
print('\nby half:')
for v, g in pick.groupby('half'):
    print(f'  {v}: n={len(g)} chal_truth={int(g.chal_is_truth.sum())} leader_truth={int(g.leader_truth.sum())}')
print('\nall-pairs (no pick): chal_truth', int(q.chal_is_truth.sum()), '| leader_truth', int(q.leader_is_truth.sum()))
q2 = q.merge(mols[['mid', 'has_gl', 'half']], on='mid')
for v, g in q2.groupby('has_gl'):
    print(f'  has_gl={v}: pairs={len(g)} chal={int(g.chal_is_truth.sum())} lead={int(g.leader_is_truth.sum())}')
