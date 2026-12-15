import pandas as pd, numpy as np, pyarrow.parquet as pq, collections, pickle
t = pd.read_parquet('data/test.parquet')
# key test spectra by (adduct, round pepmass to 2, npeaks)
keys = collections.defaultdict(list)
for i, r in t.iterrows():
    keys[(r.adduct, round(float(r.precursor_mz), 2), len(r.ms2_mzs))].append(i)
print('test keys', len(keys))
T = {i: (np.asarray(t.ms2_mzs[i], float), np.asarray(t.ms2_normalized_intensities[i], float)) for i in range(len(t))}
pf = pq.ParquetFile('data/enveda-180-filtered.parquet')
print('groups', pf.metadata.num_row_groups)
cols = ['pepmass', 'adduct', 'num_peaks', 'mzs', 'intensities', 'inchikey', 'instrument']
hits = {}
for rg in range(pf.metadata.num_row_groups):
    d = pf.read_row_group(rg, columns=cols).to_pandas()
    p = pd.to_numeric(d.pepmass, errors='coerce')
    for j, r in d.iterrows():
        k = (str(r.adduct), round(float(p[j]), 2), int(r.num_peaks))
        if k not in keys:
            continue
        qm = np.asarray(r.mzs, float); qi = np.asarray(r.intensities, float)
        for i in keys[k]:
            tm, ti = T[i]
            if len(tm) != len(qm):
                continue
            if np.allclose(np.sort(tm), np.sort(qm), atol=1e-4):
                hits[i] = (r.inchikey, float(p[j]), str(r.adduct), int(r.num_peaks), float(np.max(np.abs(ti - qi)) if len(qi) == len(tm) else -1))
    if rg % 5 == 0:
        print('rg', rg, 'hits', len(hits), flush=True)
print('matched', len(hits), 'of', len(t))
pickle.dump(hits, open('analysis/deepseek/br_trans_hits.pkl', 'wb'))
for i in range(5):
    print(i, t.molecule_id[i], hits.get(i))
