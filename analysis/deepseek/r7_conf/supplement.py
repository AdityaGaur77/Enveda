"""R7_CONF supplement: all-half bootstrap CIs (test half is empty), differing fires, W/L anatomy."""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import measure_conf as M  # noqa: E402  (wraps stdout for cp1252 consoles on import)

uni = M.load_universe()
A = M.arm_universe(uni)
F = {k: M.run_arms(A, cap=k[1])[k] for k in M.ARMS}
all_mids = sorted(A)
N = M.N_BENCH

vec_full = {k: np.array([F[k].get(m, 0.0) for m in all_mids]) for k in M.ARMS}
rng = np.random.default_rng(0)
idx = rng.integers(0, len(all_mids), size=(10000, len(all_mids)))

def ci(v):
    s = v[idx].sum(axis=1) / N
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))

print('all-half arm CIs (resample all 1016 bench mols):')
for k in M.ARMS:
    lo, hi = ci(vec_full[k])
    v = vec_full[k]
    print(f"  {M.ARM_NAME[k]:18s} dMRR {v.sum()/N:+.5f} [{lo:+.5f},{hi:+.5f}] fires {int((v != 0).any() and sum(1 for m in all_mids if m in F[k]))}")
print('all-half paired deltas:')
for a, b in [(('conf', 15), ('margin', 15)), (('entropy', 15), ('margin', 15)),
             (('conf', 30), ('margin', 30)), (('entropy', 30), ('margin', 30)),
             (('margin', 30), ('margin', 15))]:
    d = vec_full[a] - vec_full[b]
    lo, hi = ci(d)
    nz = [(all_mids[i], round(float(d[i]), 4)) for i in np.nonzero(d)[0]]
    print(f"  {M.ARM_NAME[a]} - {M.ARM_NAME[b]}: {d.sum()/N:+.5f} [{lo:+.5f},{hi:+.5f}] nonzero at {nz}")

# differing fires conf15 vs margin15
s_m15 = list(F[('margin', 15)]); s_c15 = list(F[('conf', 15)])
print('\nconf15-only fires:', [(m, A[m]['out'] if 'out' in A[m] else round(A[m]['drr'], 3), round(A[m]['conf'], 4), round(A[m]['margin'], 3)) for m in s_c15 if m not in F[('margin', 15)]])
print('margin15-only fires:', [(m, round(A[m]['drr'], 3), round(A[m]['conf'], 4), round(A[m]['margin'], 3)) for m in s_m15 if m not in F[('conf', 15)]])

# W/L anatomy
D = pd.read_csv(os.path.join(HERE, 'fire_mols.csv'))
print('\nW/L mols:')
print(D[D.out.isin(['W', 'L'])].to_string(index=False))
print('\nrho(conf,ent) =', round(float(D[['conf', 'ent']].corr(method='spearman').iloc[0, 1]), 3))
print('conf decile range: mean', round(float(D.conf.mean()), 4), 'max', round(float(D.conf.max()), 4),
      '| ent range', round(float(D.ent.min()), 3), '-', round(float(D.ent.max()), 3))
print('fit-half decided events: W', len(D[(D.out == 'W') & (D.half == 'fit')]), 'L', len(D[(D.out == 'L') & (D.half == 'fit')]),
      '| test-half: W', len(D[(D.out == 'W') & (D.half == 'test')]), 'L', len(D[(D.out == 'L') & (D.half == 'test')]))
# fires 16-30 by margin: any decided?
m30 = list(F[('margin', 30)])
extra = [m for m in m30 if m not in F[('margin', 15)]]
print('margin30 extra fires (16-30):', len(extra), 'decided:', sum(1 for m in extra if A[m]['drr'] != 0))
c30 = list(F[('conf', 30)])
extrac = [m for m in c30 if m not in F[('conf', 15)]]
print('conf30 extra fires (16-30):', len(extrac), 'decided:', sum(1 for m in extrac if A[m]['drr'] != 0))
