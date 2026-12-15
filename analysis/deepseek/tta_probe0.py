import numpy as np, pandas as pd, glob, os
ROOT = r'C:/Users/adity/Downloads/Enveda'
PCT = f'{ROOT}/ext/ahmedberatozer__casmi26-pubchem-tier'
for f in sorted(glob.glob(PCT + '/*')):
    print(os.path.basename(f), os.path.getsize(f) // 1024, 'KB')
m = np.load(f'{PCT}/pc_mass.npy', mmap_mode='r')
print('pc_mass', m.shape, m.dtype, m[:5], m.min(), m.max(), 'sorted', bool(np.all(np.diff(m[:10000]) >= 0)))
for mass in (200.0, 300.0, 400.0, 500.0, 600.0, 800.0, 1000.0):
    tol = mass * 10e-6
    a = int(np.searchsorted(m, mass - tol, 'left')); b = int(np.searchsorted(m, mass + tol, 'right'))
    print(f'window +-10ppm at {mass}: {b-a} rows')
print()
hm = pd.read_parquet(f'{ROOT}/work/hardbench/bench_hard_mols.parquet')
print(hm.shape, list(hm.columns))
print(hm.groupby('stratum').size())
print(hm[['n_window' if 'n_window' in hm.columns else hm.columns[0]]].head())
print(hm.describe().T.to_string())
