"""BR_TRANS step 4: how much transductive structure does the VISIBLE test set itself have?
(not the hidden set - the hidden run has ~400 enveda-180 molecules; this is the only member of that
 family we can see, and it is the same instrument/library)

- rebuild the N1C edge rule on data/test.parquet exactly as net_iso.py does for the bench
- split edges by |dprecursor|: <= 0.5 Da (same formula: duplicate or isomer) vs > 0.5 (derivative)
- count molecule pairs whose precursor is within 5 ppm (the only way two lists can share candidates)
Out: analysis/deepseek/work/test_graph.txt + json
"""
import pickle, json, collections, numpy as np, pandas as pd
t = pd.read_parquet('data/test.parquet', columns=['molecule_id', 'spectrum_id', 'adduct', 'precursor_mz',
                                                  'ms2_mzs', 'ms2_normalized_intensities'])
print('rows', len(t), 'mids', t.molecule_id.nunique())
SP = {}
for (m, ad), g in t.groupby(['molecule_id', 'adduct']):
    pr = float(np.median(g.precursor_mz))
    mz = np.concatenate([np.asarray(x, float) for x in g.ms2_mzs])
    it = np.concatenate([np.asarray(x, float) / max(float(np.max(x)) if len(x) else 1.0, 1e-9) for x in g.ms2_normalized_intensities])
    k = mz < pr - 1.5; mz, it = mz[k], it[k]
    if not len(mz): continue
    u, inv = np.unique(np.round(mz, 2), return_inverse=True); w = np.zeros(len(u)); np.maximum.at(w, inv, it)
    o = np.argsort(-w)[:120]; u, w = u[o], np.sqrt(w[o]); oo = np.argsort(u)
    SP.setdefault(m, {})[str(ad)] = (u[oo], (w / max(np.linalg.norm(w), 1e-12))[oo], pr)
print('mids with spectra', len(SP), 'adducts', collections.Counter(len(v) for v in SP.values()))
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
K = sorted(SP); E = []
for x in range(len(K)):
    for y in range(x + 1, len(K)):
        best = None; bestsh = None
        for ad in set(SP[K[x]]) & set(SP[K[y]]):
            sh = abs(SP[K[x]][ad][2] - SP[K[y]][ad][2])
            if sh > 200: continue
            s, n = mcos(SP[K[x]][ad], SP[K[y]][ad])
            if n >= 6 and s >= 0.6 and (best is None or s > best): best, bestsh = s, sh
        if best is not None: E.append((K[x], K[y], best, bestsh))
print('edges >= .6', len(E), 'nodes', len({e[0] for e in E} | {e[1] for e in E}))
print('|dm| <= 0.5 Da', sum(e[3] <= 0.5 for e in E), '|dm| > 0.5', sum(e[3] > 0.5 for e in E))
print('w histogram', collections.Counter(round(e[2], 1) for e in E).most_common())
# 5 ppm pairs (candidate sharing)
rows = t.groupby('molecule_id').agg(ad=('adduct', 'first'), mz=('precursor_mz', 'median')).reset_index()
ppm = []
for i in range(len(rows)):
    for j in range(i + 1, len(rows)):
        if rows.ad[i] != rows.ad[j]: continue
        dppm = abs(rows.mz[i] - rows.mz[j]) / rows.mz[i] * 1e6
        if dppm <= 5: ppm.append((rows.molecule_id[i], rows.molecule_id[j], round(dppm, 2)))
print('molecule pairs within 5 ppm (same adduct):', len(ppm), 'mols touched', len({x for p in ppm for x in p[:2]}))
print('  of the N1C edges, |dm| <= 0.5 and no 5 ppm pair:', sum(1 for e in E if e[3] <= 0.5))
json.dump({'edges': [[a, b, w, sh] for a, b, w, sh in E], 'ppm_pairs': ppm,
           'mids': sorted(SP)}, open('analysis/deepseek/work/test_graph.json', 'w'), indent=1)
print('saved work/test_graph.json')
