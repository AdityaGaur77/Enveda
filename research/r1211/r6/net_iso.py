"""R6 step 1: spectral network among the 1,236 NON-example isobench queries (N1C edge rule: same adduct, modified
cosine >= TAU, >= 6 matched peaks; spectra prepared exactly as cell_15 N1C). Output research/r1211/r6/iso_edges.parquet
+ iso_spec.pkl. Query spectra = that library's train rows of the query key (max 4 per adduct)."""
import pickle, numpy as np, pandas as pd, pyarrow.parquet as pq, sys, time
TAU = 0.5
d = pd.read_parquet('work/isobench/features.parquet', columns=['mid', 'truth'])
d = d[~d.mid.str.contains('enveda', case=False)]
mids = sorted(d.mid.unique()); need = {}
for m in mids: lib, k = m.split(':'); need.setdefault(k[:14], set()).add(lib)
cols = ['inchikey14', 'ingest_lib', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities']
pf = pq.ParquetFile('data/train.parquet'); rows = []
for rg in range(pf.metadata.num_row_groups):
    t = pf.read_row_group(rg, columns=cols).to_pandas()
    t = t[t.inchikey14.isin(need.keys())]
    t = t[[lib in need[k] for k, lib in zip(t.inchikey14, t.ingest_lib)]]
    if len(t): rows.append(t)
T = pd.concat(rows); T['mid'] = T.ingest_lib + ':' + T.inchikey14
T = T.groupby(['mid', 'adduct']).head(4)
SP = {}
for (m, ad), g in T.groupby(['mid', 'adduct']):
    pr = float(np.median(g.precursor_mz))
    mz = np.concatenate([np.asarray(x, float) for x in g.ms2_mzs])
    it = np.concatenate([np.asarray(x, float) / max(float(np.max(x)) if len(x) else 1.0, 1e-9) for x in g.ms2_normalized_intensities])
    k = mz < pr - 1.5; mz, it = mz[k], it[k]
    if not len(mz): continue
    u, inv = np.unique(np.round(mz, 2), return_inverse=True); w = np.zeros(len(u)); np.maximum.at(w, inv, it)
    o = np.argsort(-w)[:120]; u, w = u[o], np.sqrt(w[o]); oo = np.argsort(u)
    SP.setdefault(m, {})[str(ad)] = (u[oo], (w / max(np.linalg.norm(w), 1e-12))[oo], pr)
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
K = sorted(SP); E = []; t0 = time.time()
for x in range(len(K)):
    for y in range(x + 1, len(K)):
        best = None
        for ad in set(SP[K[x]]) & set(SP[K[y]]):
            if abs(SP[K[x]][ad][2] - SP[K[y]][ad][2]) > 200: continue
            s, n = mcos(SP[K[x]][ad], SP[K[y]][ad])
            if n >= 6 and s >= TAU and (best is None or s > best): best = s
        if best is not None: E.append((K[x], K[y], best))
pd.DataFrame(E, columns=['a', 'b', 'w']).to_parquet('research/r1211/r6/iso_edges.parquet')
pickle.dump(SP, open('research/r1211/r6/iso_spec.pkl', 'wb'))
deg = pd.Series([e[0] for e in E] + [e[1] for e in E]).value_counts()
print('queries with spectra', len(K), 'edges', len(E), 'edges>=0.6', sum(e[2] >= 0.6 for e in E), 'nodes with nbr', len(deg), f'{time.time()-t0:.0f}s')
