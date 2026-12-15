"""BR_TRANS step 7: are there duplicate compounds under different molecule_ids in the visible test set?
The 34 same-mass pairs (within 5 ppm, same adduct) are iso-pair candidates. A duplicate (one compound,
two molecule_ids) would additionally show a near-identical spectrum pair. Here: max modified cosine over
single-spectrum pairs for each of those 34 pairs. Out: analysis/deepseek/work/test_dup.txt
"""
import json, collections, numpy as np, pandas as pd
t = pd.read_parquet('data/test.parquet', columns=['molecule_id', 'spectrum_id', 'adduct', 'precursor_mz',
                                                  'ms2_mzs', 'ms2_normalized_intensities'])
SP = {}
for r in t.itertuples(index=False):
    pr = float(r.precursor_mz)
    mz = np.asarray(r.ms2_mzs, float); it = np.asarray(r.ms2_normalized_intensities, float)
    it = it / max(float(np.max(it)) if len(it) else 1.0, 1e-9)
    k = mz < pr - 1.5
    mz, it = mz[k], it[k]
    if not len(mz): continue
    u, inv = np.unique(np.round(mz, 2), return_inverse=True); w = np.zeros(len(u)); np.maximum.at(w, inv, it)
    o = np.argsort(-w)[:120]; u, w = u[o], np.sqrt(w[o]); oo = np.argsort(u)
    SP[(r.molecule_id, str(r.adduct), r.spectrum_id)] = (u[oo], (w / max(np.linalg.norm(w), 1e-12))[oo], pr)
def mcos(a, b):
    (ma, ia, pa), (mb, ib, pb) = a, b; sh = pa - pb
    if abs(sh) > 200: return 0.0, 0
    cand = []
    for off in (0.0, sh):
        lo = np.searchsorted(mb, ma - off - 0.0101, 'left'); hi = np.searchsorted(mb, ma - off + 0.0101, 'right')
        for i in range(len(ma)):
            for j in range(lo[i], hi[i]): cand.append((ia[i] * ib[j], i, j))
    cand.sort(reverse=True); ui, uj, s, n = set(), set(), 0.0, 0
    for v, i, j in cand:
        if i in ui or j in uj: continue
        ui.add(i); uj.add(j); s += v; n += 1
    return s, n
rows = t.groupby('molecule_id').agg(ad=('adduct', 'first'), mz=('precursor_mz', 'median')).reset_index()
pairs = []
for i in range(len(rows)):
    for j in range(i + 1, len(rows)):
        if rows.ad[i] != rows.ad[j]: continue
        dppm = abs(rows.mz[i] - rows.mz[j]) / rows.mz[i] * 1e6
        if dppm <= 5: pairs.append((rows.molecule_id[i], rows.molecule_id[j], rows.ad[i], dppm, abs(rows.mz[i] - rows.mz[j])))
print('same-mass pairs', len(pairs))
out = []
for a, b, ad, dppm, dmda in pairs:
    sa = [(k, v) for k, v in SP.items() if k[0] == a and k[1] == str(ad)]
    sb = [(k, v) for k, v in SP.items() if k[0] == b and k[1] == str(ad)]
    best = (0.0, 0, None)
    for ka, va in sa:
        for kb, vb in sb:
            s, n = mcos(va, vb)
            if s > best[0]: best = (s, n, (ka[2], kb[2]))
    out.append((a, b, str(ad), round(dppm, 2), round(dmda, 4), round(best[0], 3), best[1]))
out.sort(key=lambda r: -r[5])
print('%-9s %-9s %-8s %6s %8s %6s %4s' % ('a', 'b', 'adduct', 'ppm', 'dmass', 'mcos', 'n'))
for r in out: print('%-9s %-9s %-8s %6.2f %8.4f %6.3f %4d' % r)
print('\npairs with max single-spectrum cosine >= .6:', sum(r[5] >= 0.6 for r in out))
print('pairs with max cosine >= .9:', sum(r[5] >= 0.9 for r in out))
json.dump(out, open('analysis/deepseek/work/test_dup.json', 'w'), indent=1)
