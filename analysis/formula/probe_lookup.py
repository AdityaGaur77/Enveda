"""Cost probe for the lookup mode: how many enveda-180 rows are in the candidate windows, and what does reading their
ms2 arrays cost (full filtered read vs a DNF window filter)? (local dev only)"""
import time, os, sys
import numpy as np, pandas as pd, pyarrow.parquet as pq, psutil

D = 'C:/Users/adity/Downloads/Enveda/data/'
P = psutil.Process()
te = pd.read_parquet(D + 'test.parquet', columns=['molecule_id', 'spectrum_id', 'adduct', 'precursor_mz'])
te['molecule_id'] = te.molecule_id.astype(str)
tr = pd.read_parquet(D + 'train.parquet', columns=['ingest_lib', 'inchikey14', 'normalized_smiles', 'precursor_mz',
                                                  'adduct', 'num_peaks', 'base_peak_intensity'],
                     filters=[('ingest_lib', '==', 'enveda-180')])
tr = tr[tr.ingest_lib.astype(str) == 'enveda-180']
print('enveda rows', len(tr), 'rss MB', round(P.memory_info().rss / 2**20))

o = np.argsort(tr.precursor_mz.values)
pm = tr.precursor_mz.values[o]
adm = tr.adduct.values[o]
need = np.zeros(len(tr), bool)
tot = 0
for r in te.itertuples():
    lo = np.searchsorted(pm, float(r.precursor_mz) - 0.01, 'left')
    hi = np.searchsorted(pm, float(r.precursor_mz) + 0.01, 'right')
    sel = o[lo:hi]
    sel = sel[adm[lo:hi] == str(r.adduct)]
    need[sel] = True
print('window rows (union over 1213 spectra)', int(need.sum()), 'of', len(tr),
      '| per spectrum median', int(np.median([0])))
rows_needed = int(need.sum())

t = time.time()
full = pd.read_parquet(D + 'train.parquet',
                       columns=['ingest_lib', 'inchikey14', 'normalized_smiles', 'precursor_mz', 'adduct', 'ms2_mzs',
                                'ms2_normalized_intensities'],
                       filters=[('ingest_lib', '==', 'enveda-180')])
print('FULL ms2 read', round(time.time() - t, 1), 's rows', len(full), 'rss MB', round(P.memory_info().rss / 2**20))
del full
import gc; gc.collect()

# DNF window filter: OR of (precursor in [lo,hi] AND adduct == a) conjunctions
w = []
for a, g in te.groupby('adduct'):
    for p in g.precursor_mz.astype(float).unique():
        w.append([('ingest_lib', '==', 'enveda-180'), ('adduct', '==', str(a)),
                  ('precursor_mz', '>=', p - 0.01), ('precursor_mz', '<=', p + 0.01)])
print('filter clauses', len(w))
t = time.time()
sub = pd.read_parquet(D + 'train.parquet',
                      columns=['ingest_lib', 'inchikey14', 'normalized_smiles', 'precursor_mz', 'adduct', 'ms2_mzs',
                               'ms2_normalized_intensities'], filters=w)
print('DNF read', round(time.time() - t, 1), 's rows', len(sub), 'rss MB', round(P.memory_info().rss / 2**20))
print('sub rows within window (check)', int(len(sub)))
