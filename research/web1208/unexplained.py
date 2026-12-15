"""How much MS2 intensity is NOT explained by any sub-formula of the true formula?  Per library, [M+H]+ only.
If enveda-np-examples (same acquisition pipeline as the hidden test) carries much more unexplained intensity than other
libraries on the SAME molecules, test spectra are chimeric/noisy and a formula-consistency peak filter is worth testing.
"""
import sys
import numpy as np
import pyarrow.parquet as pq
import pyarrow.compute as pc
sys.path.insert(0, r"C:/Users/adity/Downloads/Enveda/analysis/msgpt")
from panel_mist import subformulae, PROTON

TR = r"C:/Users/adity/Downloads/Enveda/data/train.parquet"
LIBS = ["enveda-np-examples", "enveda-180", "gnps", "mona", "massbank", "riken", "msdial", "pluskal_ms2"]
PPM, MIN_TOL, TOPN = 10.0, 0.003, 60
H = 1.0078250319

def frac_unexpl(mz, it, formula, prec):
    mz = np.asarray(mz, float); it = np.asarray(it, float)
    k = (mz < prec - 0.5) & (it > 0); mz, it = mz[k], it[k]
    if len(it) < 3: return None
    if len(it) > TOPN:
        o = np.argsort(it)[-TOPN:]; mz, it = mz[o], it[o]
    masses, _ = subformulae(formula)
    ok = np.zeros(len(mz), bool)
    for d in (0.0, -H, +H):  # even-electron, radical (+/-H) fragment ions
        neutral = mz - PROTON + d
        tol = np.maximum(MIN_TOL, mz * PPM * 1e-6)
        a = np.searchsorted(masses, neutral - tol); b = np.searchsorted(masses, neutral + tol)
        ok |= b > a
    return float(it[~ok].sum() / it.sum()), float((~ok).mean())

def main():
    import pyarrow as pa
    pf = pq.ParquetFile(TR)
    cols = ["ingest_lib", "inchikey14", "molecular_formula", "adduct", "precursor_mz", "ms2_mzs", "ms2_normalized_intensities"]
    parts = []
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=cols)
        m = pc.and_(pc.is_in(t["ingest_lib"], value_set=pa.array(LIBS)), pc.equal(t["adduct"], "[M+H]+"))
        parts.append(t.filter(m))
    t = pa.concat_tables(parts).to_pandas()
    npk = set(t.loc[t.ingest_lib == "enveda-np-examples", "inchikey14"])
    rng = np.random.default_rng(0)
    out = {}
    for lib in LIBS:
        d = t[t.ingest_lib == lib]
        same = d[d.inchikey14.isin(npk)] if lib != "enveda-np-examples" else d
        for tag, dd in (("same250", same), ("random", d.sample(min(len(d), 1500), random_state=0))):
            if tag == "same250" and len(dd) > 1500: dd = dd.sample(1500, random_state=0)
            if len(dd) == 0: continue
            v = [frac_unexpl(a, b, f, p) for a, b, f, p in zip(dd.ms2_mzs, dd.ms2_normalized_intensities, dd.molecular_formula, dd.precursor_mz)]
            v = np.array([x for x in v if x is not None])
            if len(v) == 0: continue
            print(f"{lib:20s} {tag:8s} n={len(v):5d} unexpl_int mean {v[:,0].mean():.3f} median {np.median(v[:,0]):.3f} p75 {np.quantile(v[:,0],.75):.3f} | unexpl_peaks mean {v[:,1].mean():.3f}", flush=True)

if __name__ == "__main__":
    main()
