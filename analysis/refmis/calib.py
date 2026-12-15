"""Reference-mismatch calibration: for each enveda-np-examples structure (timsTOF query), best cosine of its spectra
vs reference spectra (other public libraries, same adduct) of the TRUE structure and of WRONG same-formula structures.
If wrong structures with references score low while the truth scores high, a low best cosine is evidence against
a candidate. usage: python analysis/refmis/calib.py  -> work/refmis/calib.parquet + printed table"""
import numpy as np, pandas as pd, pyarrow.parquet as pq, pyarrow.compute as pc
from pathlib import Path
TR = 'data/train.parquet'; OUT = Path('work/refmis'); OUT.mkdir(parents=True, exist_ok=True)
COLS = ['ingest_lib', 'inchikey14', 'molecular_formula', 'adduct', 'ms2_mzs', 'ms2_normalized_intensities']
t = pq.read_table(TR, columns=['ingest_lib', 'molecular_formula'])
ex_f = set(pc.filter(t['molecular_formula'], pc.equal(t['ingest_lib'], 'enveda-np-examples')).to_pylist())
d = pq.read_table(TR, columns=COLS, filters=[('molecular_formula', 'in', list(ex_f))]).to_pandas()
d = d[d.ingest_lib != 'enveda-180']          # E180X handles enveda-180 separately
q = d[d.ingest_lib == 'enveda-np-examples']; r = d[d.ingest_lib != 'enveda-np-examples']
print('queries', q.inchikey14.nunique(), 'query spectra', len(q), 'ref spectra', len(r), 'ref structures', r.inchikey14.nunique())

def cos(m1, i1, m2, i2, tol=0.02, min_match=3):
    # greedy matched-peak cosine on sqrt intensities
    a = np.sqrt(np.asarray(i1, float)); b = np.sqrt(np.asarray(i2, float))
    m1 = np.asarray(m1, float); m2 = np.asarray(m2, float)
    if len(m1) == 0 or len(m2) == 0: return 0.0
    diff = np.abs(m1[:, None] - m2[None, :]); ii, jj = np.nonzero(diff <= tol)
    if len(ii) == 0: return 0.0
    o = np.argsort(-(a[ii] * b[jj])); used1, used2, s, n = set(), set(), 0.0, 0
    for k in o:
        x, y = ii[k], jj[k]
        if x in used1 or y in used2: continue
        used1.add(x); used2.add(y); s += a[x] * b[y]; n += 1
    return s / (np.linalg.norm(a) * np.linalg.norm(b)) if n >= min_match else 0.0

MAXR = 20
rg = {k: g.head(MAXR) for k, g in r.groupby(['inchikey14', 'adduct'])}
rows = []
for (ik, f), qg in q.groupby(['inchikey14', 'molecular_formula']):
    cands = r.loc[r.molecular_formula == f, 'inchikey14'].unique()
    for c in cands:
        best, nref = 0.0, 0
        for _, qs in qg.iterrows():
            g = rg.get((c, qs.adduct))
            if g is None: continue
            nref += len(g)
            for m2, i2 in zip(g.ms2_mzs, g.ms2_normalized_intensities):
                best = max(best, cos(qs.ms2_mzs, qs.ms2_normalized_intensities, m2, i2))
        if nref: rows.append(dict(query=ik, cand=c, true=c == ik, best=best, nref=nref))
res = pd.DataFrame(rows); res.to_parquet(OUT / 'calib.parquet')
print('pairs', len(res), 'true pairs', int(res.true.sum()), 'queries with >=1 wrong ref cand', res[~res.true]['query'].nunique())
for tau in (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7):
    print(f'best<{tau}: true {np.mean(res[res.true].best < tau):.3f}  wrong {np.mean(res[~res.true].best < tau):.3f}')
