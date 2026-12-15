"""Neutral-loss-cued structural selection probe on r5 clean."""
import sys, numpy as np
sys.path.insert(0, 'analysis/deepseek')
from n3_harness import build
import pandas as pd
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')

D, F = build()
W = 'analysis/deepseek/work/'
sp = pd.read_parquet(W + 'r5_spectra.parquet').groupby('key')

def loss_intensity(rows, loss, ppm=10.0):
    """max intensity (rel. base) of a peak matching precursor - loss."""
    best = 0.0
    for r in rows:
        mz = np.asarray(r.mzs, float); it = np.asarray(r.its, float)
        if len(mz) == 0: continue
        tgt = float(r.precursor_mz) - loss
        tol = tgt * ppm * 1e-6
        m = np.abs(mz - tgt) <= max(tol, 0.01)
        if m.any():
            best = max(best, float(it[m].max()))
    return best

LOSSES = dict(sugar162=162.0528, gluc176=176.0321, deoxy146=146.0579, co2=43.9898, nh3=17.0265, h2o=18.0106)
cnt = {k: 0 for k in LOSSES}
for d in D:
    rows = list(sp.get_group(d['qk']).itertuples())
    for k, v in LOSSES.items():
        if loss_intensity(rows, v) >= 0.05:
            cnt[k] += 1
print('lists with loss peak (int>=0.05):', cnt)

# how often is truth sugar / cooh / amine, split by whether the cue is present
def flag(d, f):
    z = F[d['qk']][f]
    return z
n = 0
tab = []
for d in D:
    if d['t'] == 0: continue
    rows = list(sp.get_group(d['qk']).itertuples())
    sug = loss_intensity(rows, LOSSES['sugar162']) >= 0.05
    tsug = F[d['qk']]['sugar'][d['t'] - 1] == 1
    lsug = F[d['qk']]['sugar'][0] == 1
    tab.append((sug, tsug, lsug, d['t']))
import collections
print('cue, truth-sugar, leader-sugar counts:')
c = collections.Counter((a, b, c) for a, b, c, _ in tab)
for k, v in sorted(c.items()): print('  cue=%s truth=%s leader=%s : %d' % (k + (v,)))
print('\nwithin cue=True: truth sugar %d/%d' % (sum(1 for a,b,c,t in tab if a and b), sum(1 for a,b,c,t in tab if a)))
print('within cue=False: truth sugar %d/%d' % (sum(1 for a,b,c,t in tab if not a and b), sum(1 for a,b,c,t in tab if not a)))
