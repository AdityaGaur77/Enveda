"""Class-1 library-search check on enveda-np-examples (same instrument and pipeline as the hidden test).

For each np-examples structure, query with its np-examples spectra against the library with the
np-examples spectra removed (and optionally other libraries removed). Rank library structures inside
+-10 ppm of the measured neutral mass by spectral similarity. Report coverage, top-1 and MRR@25.
"""
import sys
import time

import numpy as np

sys.path.insert(0, r'C:/Users/adity/Downloads/Enveda/ext/ahmedberatozer__casmi26-v4b-models/code')
from casmi.library import Library, SearchCfg  # noqa: E402

W = r'C:/Users/adity/Downloads/Enveda/work/cache'
LIBS = ['enveda-180', 'pluskal_ms2', 'riken', 'gnps', 'massbank', 'mona', 'spectraverse',
        'msdial', 'drug_plus', 'enveda-np-examples', 'masaryk']
NP = LIBS.index('enveda-np-examples')
E180 = LIBS.index('enveda-180')

L = Library(W)
nm = L.meta.nm.values.astype(np.float64)
qidx = np.where(L.lib == NP)[0]
groups = {}
for i in qidx:
    groups.setdefault(int(L.sid[i]), []).append(int(i))
print('query structures', len(groups), 'spectra', len(qidx))

SETUPS = {
    'all_but_np': L.lib == NP,
    'no_np_no_e180': (L.lib == NP) | (L.lib == E180),
}
cfg = SearchCfg()


def spec(i):
    a, b = L.off[i], L.off[i + 1]
    return L.mz[a:b].astype(np.float64), L.it[a:b].astype(np.float64), int(L.mode[i])


for name, excl in SETUPS.items():
    t0 = time.time()
    stats = {k: [] for k in ['max', 'mean', 'top3', 'summax']}
    cover = 0
    for sid, idx in groups.items():
        queries = [spec(i) for i in idx]
        target = float(np.nanmedian(nm[idx]))
        # per-query best similarity per structure, to build a sum-of-max aggregate
        per_struct = {}
        for q in queries:
            res, _ = L.direct_search([q], target, cfg, exclude=excl)
            for s, v in res.items():
                per_struct.setdefault(s, []).append(v['max'])
        res_all, _ = L.direct_search(queries, target, cfg, exclude=excl)
        if sid in res_all:
            cover += 1
        for agg in stats:
            if not res_all:
                stats[agg].append(0.0)
                continue
            if agg == 'summax':
                sc = {s: float(np.sum(v)) for s, v in per_struct.items()}
            else:
                sc = {s: v[agg] for s, v in res_all.items()}
            order = sorted(sc, key=lambda s: -sc[s])
            rr = 0.0
            for r, s in enumerate(order[:25], 1):
                if s == sid:
                    rr = 1.0 / r
                    break
            stats[agg].append(rr)
    n = len(groups)
    print(f'[{name}] coverage {cover}/{n} = {cover / n:.3f}  ({time.time() - t0:.0f}s)')
    for agg, v in stats.items():
        v = np.asarray(v)
        print(f'   agg={agg:7s} MRR@25 {v.mean():.4f}  top1 {(v == 1).mean():.4f}  '
              f'MRR|covered {v.sum() / max(cover, 1):.4f}')
