"""Lookup-mode cost probe: how to get the sibling reference spectra (same-formula enveda-180 structures) cheaply.

    python analysis/formula/probe_lookup3.py isin      # pyarrow dataset scan with inchikey14.isin(universe)
    python analysis/formula/probe_lookup3.py pq        # parquet file iter_batches, keep only needed rows

Also reports the real cos_best_annotation / cos_best_other distribution for the accepted molecules, i.e. the numbers the
lookup audit will carry (local dev only; reuses the cell's own table/join/universe functions).
"""
import sys, time, glob
import numpy as np, pandas as pd, psutil

D = 'C:/Users/adity/Downloads/Enveda/'
sys.path.insert(0, D + 'kaggle/p500')
import formula_cell as FC

P = psutil.Process()
mode = sys.argv[1] if len(sys.argv) > 1 else 'isin'

t0 = time.time()
te = pd.read_parquet(D + 'data/test.parquet', columns=['molecule_id', 'spectrum_id', 'adduct', 'precursor_mz',
                                                       'ms2_mzs', 'ms2_normalized_intensities', 'ionization_mode',
                                                       'base_peak_intensity'])
te['molecule_id'] = te.molecule_id.astype(str)
te['num_peaks'] = te.ms2_mzs.map(len)
te['k'] = te.precursor_mz.astype(float).round(4)
te['base_peak_intensity'] = te.base_peak_intensity.astype(float).fillna(-1.0)
tr = pd.read_parquet(D + 'data/train.parquet', columns=['ingest_lib', 'normalized_smiles', 'inchikey14',
                                                        'precursor_mz', 'adduct', 'num_peaks',
                                                        'base_peak_intensity'],
                     filters=[('ingest_lib', '==', 'enveda-180')])
tr = tr[tr.ingest_lib.astype(str) == 'enveda-180']
tr = tr.assign(k=tr.precursor_mz.astype(float).round(4), base_peak_intensity=tr.base_peak_intensity.astype(float).fillna(-1.0))
aud = {}
st = FC._ft_struct(tr, aud)
hit = FC._ft_hits(te, tr, st, aud)
acc, rej = FC._ft_accept(hit)
uni = FC._ft_universe(st)
print('loaded', len(te), 'test rows', len(tr), 'train rows', '| accepted', len(acc), 'rss',
      round(P.memory_info().rss / 2**20), 'MB', round(time.time() - t0, 1), 's', flush=True)

needed = set()
for F, ann, pmax in acc.values():
    needed.update(k for _, k in uni.get(F, ()))
needed_smi = set()
for F, ann, pmax in acc.values():
    needed_smi.update(s for s, _ in uni.get(F, ()))
print('needed structures', len(needed), '| isin list MB', round(len(needed) * 20 / 2**20), flush=True)
adm_adm = set(te.adduct.astype(str))

NUM = ['num_peaks', 'base_peak_intensity']
COLS = ['inchikey14', 'adduct', 'precursor_mz', 'ms2_mzs', 'ms2_normalized_intensities'] + NUM
keep = []
t = time.time()
if mode == 'isin':
    import pyarrow.dataset as ds
    d = ds.dataset(D + 'data/train.parquet', format='parquet')
    f = (ds.field('ingest_lib') == 'enveda-180') & ds.field('inchikey14').isin(sorted(needed))
    n = 0
    for b in d.scanner(columns=COLS, filter=f, batch_size=50_000).to_batches():
        n += b.num_rows
        keep.append(b)
    print('scan', n, 'rows in', round(time.time() - t, 1), 's rss', round(P.memory_info().rss / 2**20), 'MB', flush=True)
    import pyarrow as pa
    tb = pa.Table.from_batches(keep)
    print('table rss', round(P.memory_info().rss / 2**20), 'MB', flush=True)
    sub = tb.to_pandas()
else:
    import pyarrow.parquet as pq
    pf = pq.ParquetFile(D + 'data/train.parquet')
    print('row groups', pf.num_row_groups, flush=True)
    parts = []
    for b in pf.iter_batches(batch_size=100_000, columns=COLS):
        s = b.to_pandas()
        s = s[s.inchikey14.isin(needed) & s.adduct.isin(adm_adm)]
        if len(s):
            parts.append(s)
    sub = pd.concat(parts, ignore_index=True)
    print('iter', len(sub), 'rows in', round(time.time() - t, 1), 's rss', round(P.memory_info().rss / 2**20), 'MB', flush=True)
print('kept rows', len(sub), '| rss', round(P.memory_info().rss / 2**20), 'MB', flush=True)
# keep only rows that can be a reference for some test spectrum (same adduct, |dprec| <= 0.01)
sub['adm'] = sub.adduct.astype(str)
keep = np.zeros(len(sub), bool)
for a, g in sub.groupby('adm'):
    arr = np.sort(te.precursor_mz.astype(float)[te.adduct.astype(str) == a].values)
    if not len(arr):
        continue    pm = g.precursor_mz.astype(float).values
    lo = np.searchsorted(arr, pm - 0.01, 'left')
    hi = np.searchsorted(arr, pm + 0.01, 'right')
    keep[g.index.values] = hi > lo
print('in some test window:', int(keep.sum()), 'of', len(sub), '| rss', round(P.memory_info().rss / 2**20), 'MB', flush=True)
sub = sub[keep].reset_index(drop=True)
sub.to_pickle(D + 'analysis/formula/_lookup_refs.pkl')
print('saved', len(sub), 'rows', round(time.time() - t0, 1), 's')
print('elapsed', round(time.time() - t0, 1), 's')
