"""Parent library index for spectrum-only analog retrieval (site-localization study).

From data/train.parquet: spectra of the test adducts with >= 5 peaks; at most 3 random spectra per (inchikey14, adduct).
Peaks: drop the precursor region (mz > prec - 0.8), keep the 30 most intense, intensities sqrt and L2-normalised.
Output work/siteloc/lib.npz: per-spectrum key index, adduct code, prec, instrument code; CSR peaks (mz, w);
plus keys.parquet (key14 -> one SMILES).

fiora_venv python -I -X utf8 analysis/siteloc/build_lib.py
"""
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = 'C:/Users/adity/Downloads/Enveda'
OUT = f'{ROOT}/work/siteloc'
ADDUCTS = ['[M+H]+', '[M-H]-', '[M+Na]+', '[M+NH4]+', '[M+CH2O2-H]-', '[M+K]+', '[M-H2O+H]+', '[M+Cl]-', '[M-2H2O+H]+',
           '[M-H2O-H]-']
TOPN = 30
PER = 3


def main():
    pf = pq.ParquetFile(f'{ROOT}/data/train.parquet')
    meta = pf.read(columns=['inchikey14', 'adduct', 'num_peaks']).to_pandas()
    meta['row'] = np.arange(len(meta))
    m = meta[meta.adduct.isin(ADDUCTS) & (meta.num_peaks >= 5)].copy()
    m['r'] = np.random.default_rng(0).random(len(m))
    m = m.sort_values('r').groupby(['inchikey14', 'adduct']).head(PER)
    keep = np.zeros(len(meta), bool); keep[m.row.values] = True
    print('spectra kept', keep.sum(), 'keys', m.inchikey14.nunique(), flush=True)
    keys = {}; smi = {}
    K, A, P, I, OFF, MZ, W = [], [], [], [], [0], [], []
    inst_codes = {}
    start = 0
    for rg in range(pf.num_row_groups):
        t = pf.read_row_group(rg, columns=['inchikey14', 'normalized_smiles', 'adduct', 'precursor_mz', 'instrument_type',
                                           'ms2_mzs', 'ms2_normalized_intensities'])
        n = t.num_rows
        sel = np.where(keep[start:start + n])[0]
        start += n
        if not len(sel):
            continue
        d = t.take(sel).to_pandas()
        for r in d.itertuples(index=False):
            mz = np.asarray(r.ms2_mzs, np.float64); it = np.asarray(r.ms2_normalized_intensities, np.float64)
            ok = (mz < r.precursor_mz - 0.8) & (it > 0)
            mz, it = mz[ok], it[ok]
            if len(mz) < 3:
                continue
            if len(mz) > TOPN:
                ix = np.argpartition(-it, TOPN)[:TOPN]; mz, it = mz[ix], it[ix]
            o = np.argsort(mz); mz, it = mz[o], np.sqrt(it[o]); it = it / np.linalg.norm(it)
            k = r.inchikey14
            if k not in keys:
                keys[k] = len(keys); smi[k] = r.normalized_smiles
            K.append(keys[k]); A.append(ADDUCTS.index(r.adduct)); P.append(r.precursor_mz)
            ins = str(r.instrument_type); I.append(inst_codes.setdefault(ins, len(inst_codes)))
            MZ.append(mz.astype(np.float32)); W.append(it.astype(np.float32)); OFF.append(OFF[-1] + len(mz))
        print('row group', rg, 'spectra', len(K), flush=True)
    np.savez(f'{OUT}/lib.npz', key=np.array(K, np.int32), adduct=np.array(A, np.int8), prec=np.array(P, np.float64),
             inst=np.array(I, np.int16), off=np.array(OFF, np.int64), mz=np.concatenate(MZ), w=np.concatenate(W))
    kk = pd.DataFrame(dict(key=list(keys), smiles=[smi[k] for k in keys]))
    kk.to_parquet(f'{OUT}/keys.parquet')
    pd.Series(inst_codes).to_json(f'{OUT}/inst_codes.json')
    print('done', len(K), 'spectra', len(keys), 'keys')


if __name__ == '__main__':
    main()
