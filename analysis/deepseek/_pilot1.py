"""Pilot probe: enveda-180 population, per-molecule spectra, ext2 precursor-window sizes."""
import time, numpy as np, pandas as pd, pyarrow.parquet as pq

T0 = time.time()
TR = r"data/train.parquet"
COL = ["inchikey14", "normalized_smiles", "adduct", "ionization_mode", "precursor_mz", "num_peaks"]

t = pq.read_table(TR, columns=COL, filters=[("ingest_lib", "=", "enveda-180")]).to_pandas()
print("enveda-180 rows", len(t), "keys", t.inchikey14.nunique(), f"{time.time()-T0:.0f}s")
g = t.groupby("inchikey14", sort=False).size()
print("spectra/molecule:", g.describe().to_dict())
print("adducts", t.adduct.value_counts().head(12).to_dict())
print("modes", t.ionization_mode.value_counts().to_dict())
print("num_peaks", t.num_peaks.describe().to_dict())

m = pd.read_parquet("ext/extlib2/ext2_meta.parquet",
                    columns=["source", "precursor_mz", "adduct", "ionization_mode", "exact_mass"])
m = m[~m.source.astype(str).str.contains("NIST", case=False, na=False)]
print("ext2 rows after NIST drop", len(m), "of which pos", (m.ionization_mode.astype(str).str.contains("pos")).sum())
prec = np.sort(m.precursor_mz.astype(float).values)
modes = m.ionization_mode.astype(str).str.contains("pos").values

rng = np.random.default_rng(0)
keys = np.array(sorted(g.index), dtype=object)
rng.shuffle(keys)
sel = keys[:80]
sub = t[t.inchikey14.isin(sel)]
nw, nq = [], 0
for r in sub.itertuples(index=False):
    p = float(r.precursor_mz)
    tol = p * 10e-6 + 0.002
    a = np.searchsorted(prec, p - tol, "left"); b = np.searchsorted(prec, p + tol, "right")
    nw.append(b - a)
    nq += 1
nw = np.array(nw)
print("query spectra probed", nq, "precursor-window rows: mean %.2f median %d max %d, p90 %d, zeros %d" %
      (nw.mean(), np.median(nw), nw.max(), np.percentile(nw, 90), (nw == 0).sum()))
print(f"done {time.time()-T0:.0f}s")
