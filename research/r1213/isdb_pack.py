"""Build the compact ISDB-LOTUS pack for the Kaggle cell (r1213).
Streams data/isdb/isdb_lotus_{pos,neg}_energySum.mgf -> research/r1213/pack/
  isdb_meta.parquet : ik14, smiles, formula, mass (neutral monoisotopic), has_pos, has_neg
  isdb_spec_{pos,neg}.npz : ik14 (str), off (int64), mz (float32), it (uint8, 0-255 of max) ; top TOPN peaks, precursor peak dropped
python research/r1213/isdb_pack.py"""
import os, numpy as np, pandas as pd
TOPN = 40; OUT = 'research/r1213/pack/'; os.makedirs(OUT, exist_ok=True)
meta = {}
for pol in ('pos', 'neg'):
    iks, off, MZ, IT = [], [0], [], []
    ik = smi = fo = None; pm = prec = None; pk = []
    with open(f'data/isdb/isdb_lotus_{pol}_energySum.mgf', encoding='utf8', errors='ignore') as f:
        for line in f:
            c = line[:1]
            if c.isdigit():
                a = line.split(); pk.append((float(a[0]), float(a[1])))
            elif line.startswith('INCHIKEY='): ik = line[9:23]
            elif line.startswith('SMILES='): smi = line[7:].strip()
            elif line.startswith('MOLECULAR_FORMULA='): fo = line[18:].strip()
            elif line.startswith('PARENT_MASS='): pm = float(line[12:])
            elif line.startswith('PRECURSOR_MZ='): prec = float(line[13:])
            elif line.startswith('END IONS'):
                if ik:
                    m = meta.setdefault(ik, dict(smiles=smi, formula=fo, mass=pm, has_pos=False, has_neg=False))
                    p = np.array(pk, np.float64).reshape(-1, 2)
                    if prec: p = p[p[:, 0] < prec - 1.5]                  # drop the precursor peak (same as vt_core.ps_consensus)
                    if len(p):
                        p = p[np.argsort(-p[:, 1])[:TOPN]]; p = p[np.argsort(p[:, 0])]
                        iks.append(ik); MZ.append(p[:, 0].astype(np.float32))
                        IT.append(np.maximum(1, np.round(255 * p[:, 1] / p[:, 1].max())).astype(np.uint8)); off.append(off[-1] + len(p))
                        m['has_' + pol] = True
                ik = smi = fo = pm = prec = None; pk = []
    np.savez_compressed(OUT + f'isdb_spec_{pol}.npz', ik14=np.array(iks), off=np.array(off, np.int64), mz=np.concatenate(MZ), it=np.concatenate(IT))
    print(pol, 'spectra', len(iks), 'peaks/spec', round((off[-1]) / max(1, len(iks)), 1))
M = pd.DataFrame.from_dict(meta, orient='index'); M.index.name = 'ik14'; M.reset_index().to_parquet(OUT + 'isdb_meta.parquet', index=False)
print('structures', len(M)); os.system(f'ls -la {OUT}')
