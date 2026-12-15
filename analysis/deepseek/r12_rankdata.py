"""Inspect the released within-query ranker training sets.

  ext/megayak__casmi26-simulated-ranker-rows/sim_rank_rows_nofp.npz
      399,790 rows x 51 features, `blocks` names the feature blocks, Y/G/Q.
  ext/prvsiyan__casmi26-ranker-features/rank_train.npz
      142,762 rows x 31 features, Y/M/G.

Questions:
  Q1 what are the feature block names (and can we map them to p531s artefacts)?
  Q2 how many candidate rows per query group, and what fraction of groups have
     the truth present (Y=1)?
  Q3 what is the class-2 share (the situation we care about: the answer has no
     reference spectra)?
  Q4 how much signal is there at all -- e.g. train a trivial group-wise ranker
     with a group-shuffled label control on a subsample, to see whether the
     released rows are learnable and how big the control is.
"""
import numpy as np
import os

P1 = r'ext/megayak__casmi26-simulated-ranker-rows/sim_rank_rows_nofp.npz'
P2 = r'ext/prvsiyan__casmi26-ranker-features/rank_train.npz'

for P in (P1, P2):
    print('=' * 78)
    print(P, os.path.getsize(P) if os.path.isfile(P) else 'MISSING')
    if not os.path.isfile(P):
        continue
    z = np.load(P, allow_pickle=True)
    print('keys:', list(z.keys()))
    for k in z.keys():
        a = z[k]
        print('  %-10s shape=%-14s dtype=%s' % (k, a.shape, a.dtype))
        if a.ndim == 1 and a.dtype.kind in 'OUS' and a.size:
            u = np.unique(a)
            print('      values (first 40):', list(u)[:40])
        if a.ndim == 1 and a.size and a.dtype.kind in 'iuf':
            print('      min=%.4g max=%.4g mean=%.4g  n_unique=%d' % (
                a.min(), a.max(), a.mean(), len(np.unique(a))))
    if 'blocks' in z:
        print('  blocks:', list(z['blocks']))
    print()

# ---- Q2/Q3 on the megayak rows (the larger, named-block set) ----
z = np.load(P1, allow_pickle=True)
X, Y, G = z['X'], z['Y'], z['G']
Q = z['Q'] if 'Q' in z else None
print('--- group structure (megayak sim_rank_rows_nofp) ---')
order = np.argsort(G, kind='stable')
Gs, Ys = G[order], Y[order]
bnd = np.flatnonzero(np.r_[True, Gs[1:] != Gs[:-1]])
sizes = np.diff(np.r_[bnd, Gs.size])
truth_in_group = np.add.reduceat(Ys, bnd)
print('groups: %d   rows/group: median %d  mean %.1f  max %d' % (
    sizes.size, np.median(sizes), sizes.mean(), sizes.max()))
print('groups with a truth row: %d / %d (%.1f%%)' % (
    (truth_in_group > 0).sum(), sizes.size, 100.0 * (truth_in_group > 0).mean()))
print('truths per group with truth: median %.1f' % np.median(truth_in_group[truth_in_group > 0]))
if Q is not None:
    qs = Q[order][bnd]
    for q in np.unique(qs):
        m = qs == q
        print('   query set %-24s groups=%4d  truth-in-group=%.1f%%  rows/group med=%d' % (
            str(q), m.sum(), 100.0 * (truth_in_group[m] > 0).mean(), np.median(sizes[m])))
