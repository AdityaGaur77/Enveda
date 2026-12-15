import sys, numpy as np, pandas as pd
sys.path.insert(0, 'analysis/deepseek')
from n3_harness import build
from a_lists import rr, after
D, F = build()
sp = pd.read_parquet('analysis/deepseek/work/r5_spectra.parquet').groupby('key')
def loss_int(rows, loss, ppm=10.0):
    best = 0.0
    for r in rows:
        mz = np.asarray(r.mzs, float); it = np.asarray(r.its, float)
        tgt = float(r.precursor_mz) - loss; tol = max(tgt * ppm * 1e-6, 0.01)
        m = np.abs(mz - tgt) <= tol
        if m.any(): best = max(best, float(it[m].max()))
    return best
for d in D:
    rows = list(sp.get_group(d['qk']).itertuples())
    if loss_int(rows, 162.0528) >= 0.05:
        f = F[d['qk']]
        sug = [i for i in range(len(d['L'])) if f['sugar'][i] == 1]
        best = min(sug) if sug else None
        print(d['qk'], 't', d['t'], 'leader_sugar', f['sugar'][0], 'sugar idxs', sug, 'best', best,
              'gain', (after(d, best) - rr(d['t'])) if best is not None else None)
