"""Peak memory of the two ways to read only the candidate-window ms2 rows (clean process per variant).

    python analysis/formula/probe_lookup2.py read   # pd.read_parquet(filters=DNF)
    python analysis/formula/probe_lookup2.py scan   # pyarrow.dataset scanner, batched
"""
import sys, time
import numpy as np, pandas as pd, psutil

D = 'C:/Users/adity/Downloads/Enveda/data/'
P = psutil.Process()
mode = sys.argv[1] if len(sys.argv) > 1 else 'read'
te = pd.read_parquet(D + 'test.parquet', columns=['adduct', 'precursor_mz'])
base = P.memory_info().rss / 2**20
print(mode, 'rss before', round(base), 'MB')
w = []
for a, g in te.groupby('adduct'):
    for p in g.precursor_mz.astype(float).unique():
        w.append([('ingest_lib', '==', 'enveda-180'), ('adduct', '==', str(a)),
                  ('precursor_mz', '>=', p - 0.01), ('precursor_mz', '<=', p + 0.01)])
COLS = ['precursor_mz', 'adduct', 'inchikey14', 'ms2_mzs', 'ms2_normalized_intensities']
t = time.time()
if mode == 'read':
    sub = pd.read_parquet(D + 'train.parquet', columns=COLS, filters=w)
    print('read', len(sub), 'rows in', round(time.time() - t, 1), 's peak rss', round(P.memory_info().rss / 2**20), 'MB')
else:
    import pyarrow.dataset as ds
    d = ds.dataset(D + 'train.parquet', format='parquet')
    fld = ds.field
    f = None
    for conj in w:
        e = None
        for name, op, val in conj:
            x = (fld(name) == val) if op == '==' else (fld(name) >= val) if op == '>=' else (fld(name) <= val)
            e = x if e is None else (e & x)
        f = e if f is None else (f | e)
    n = 0
    peak = 0
    for b in d.scanner(columns=COLS, filter=f, batch_size=100_000).to_batches():
        n += b.num_rows
        peak = max(peak, P.memory_info().rss / 2**20)
    print('scan', n, 'rows in', round(time.time() - t, 1), 's peak rss', round(peak), 'MB')
