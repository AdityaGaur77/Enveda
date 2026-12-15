import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = r"C:\Users\adity\Downloads\Enveda\data"
te = pd.read_parquet(ROOT + r"\test.parquet", columns=["molecule_id", "precursor_mz", "adduct", "ms2_mzs"])
tr = pq.read_table(ROOT + r"\train.parquet", columns=["ingest_lib", "adduct", "precursor_mz", "ms2_mzs", "inchikey14"]).to_pandas()
print("train", tr.shape, "test", te.shape)
print("ingest_lib:", tr.ingest_lib.value_counts().to_dict())

pm = tr.precursor_mz.to_numpy()
hits = 0
for r in te.head(8).itertuples(index=False):
    m = np.abs(pm - float(r.precursor_mz)) < 1e-4
    idx = np.flatnonzero(m)
    found = None
    for i in idx:
        if str(tr.adduct.iat[i]) != str(r.adduct):
            continue
        a = np.asarray(tr.ms2_mzs.iat[i], float)
        b = np.asarray(r.ms2_mzs, float)
        if len(a) == len(b) and len(a) and np.allclose(a, b):
            found = (i, tr.inchikey14.iat[i], tr.ingest_lib.iat[i])
            break
    hits += found is not None
    print(str(r.molecule_id), round(float(r.precursor_mz), 4), r.adduct, "exact train copy:", found,
          "| same-precursor rows:", len(idx))
print("exact copies", hits, "/ 8")
