"""Is the recorded precursor_mz consistent with the structure, and does a
"heaviest peak = molecular ion" repair hold?  Read-only on data/.

Test-side fact (HANDOFF, 11-28): 686/1213 test spectra (56.6%) carry a peak
heavier than the precursor ion. If the same rows in train show large
|precursor_error_ppm|, the precursor is not the molecular ion and every mass
window in the pipeline is wrong for those molecules.
"""
import io, sys, numpy as np, pyarrow.parquet as pq, pyarrow.compute as pc

sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
P = r'C:\Users\adity\Downloads\Enveda\data\train.parquet'
f = pq.ParquetFile(P)
cols = ['adduct', 'precursor_mz', 'precursor_error_ppm', 'ms2_mzs',
        'molecular_formula', 'instrument_type', 'ingest_lib', 'inchikey14']

rows = []
for i in range(0, 21, 4):                     # 6 row groups spread over the file
    t = f.read_row_group(i, columns=cols)
    rows.append(t)
import pyarrow as pa
t = pa.concat_tables(rows)
print('rows', t.num_rows)

adduct = np.array(t['adduct'].to_pylist())
prec = np.array(t['precursor_mz'].to_pylist(), dtype=float)
ppm = np.array(t['precursor_error_ppm'].to_pylist(), dtype=float)
mzs = t['ms2_mzs'].to_pylist()

mx = np.array([max(m) if len(m) else np.nan for m in mzs])
npk = np.array([len(m) for m in mzs])
heavy = mx > prec + 0.5          # a peak heavier than the precursor ion
ok = np.isfinite(mx) & np.isfinite(prec) & (npk >= 3)
print('adducts top', {a: int((adduct == a).sum()) for a in
      ['[M+H]+', '[M-H]-', '[M+Na]+', '[M+NH4]+']})

for a in ['[M+H]+', '[M-H]-']:
    m = ok & (adduct == a)
    print(f'\n=== {a}  n={m.sum()}')
    print('  frac peak > precursor+0.5 :', round(float(heavy[m].mean()), 4))
    print('  |ppm| quantiles (all)     :', np.round(np.nanpercentile(np.abs(ppm[m]), [50, 90, 99]), 2))
    for lab, sel in (('heavy peaks', m & heavy), ('no heavy', m & ~heavy)):
        p = np.abs(ppm[sel])
        print(f'  {lab:12s} n={sel.sum():7d}  |ppm| p50 {np.nanmedian(p):8.2f}  '
              f'p90 {np.nanpercentile(p,90):9.2f}  frac|ppm|>20 {np.nanmean(p>20):.4f}  '
              f'frac|ppm|>100 {np.nanmean(p>100):.4f}')
