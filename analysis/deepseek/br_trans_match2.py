import pandas as pd, numpy as np
t = pd.read_parquet('data/test.parquet')
r = t.iloc[0]
try:
    d = pd.read_parquet('data/enveda-180-filtered.parquet',
                        columns=['pepmass','adduct','mzs','intensities','inchikey','instrument','num_peaks'],
                        filters=[('pepmass','>',375.0),('pepmass','<',375.15)])
    print('filtered rows', len(d))
    print(d[['pepmass','adduct','num_peaks','inchikey']].head(10).to_string())
    mz = np.asarray(r.ms2_mzs, float)
    for _, q in d.iterrows():
        qm = np.asarray(q.mzs, float)
        if len(qm) == len(mz) and np.allclose(np.sort(qm), np.sort(mz), atol=1e-4):
            print('MATCH', q.inchikey, q.adduct, q.pepmass, q.num_peaks)
except Exception as e:
    print('ERR', type(e).__name__, e)
