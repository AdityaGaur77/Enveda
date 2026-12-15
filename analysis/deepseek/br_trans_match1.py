import pandas as pd, numpy as np, pyarrow.parquet as pq
t = pd.read_parquet('data/test.parquet')
r = t.iloc[0]
print(r[['molecule_id','adduct','precursor_mz']].to_dict())
mz = np.asarray(r.ms2_mzs, float); it = np.asarray(r.ms2_normalized_intensities, float)
print('npeaks', len(mz), 'mz', mz[:10], 'it', it[:10])
pf = pq.ParquetFile('data/train.parquet')
cols = ['ingest_lib','inchikey14','molecular_formula','adduct','precursor_mz','ms2_mzs','ms2_normalized_intensities','instrument_type']
found = 0
for rg in range(pf.metadata.num_row_groups):
    d = pf.read_row_group(rg, columns=cols).to_pandas()
    d = d[(d.instrument_type == 'timsTOF') & (d.adduct == r.adduct) & (d.precursor_mz.sub(float(r.precursor_mz)).abs() < 0.02)]
    for _, q in d.iterrows():
        qm = np.asarray(q.ms2_mzs, float)
        if len(qm) == len(mz) and np.allclose(qm, mz, atol=1e-6):
            print('MATCH', q.ingest_lib, q.inchikey14, q.molecular_formula, q.precursor_mz)
            found += 1
    if found:
        break
print('found', found)
