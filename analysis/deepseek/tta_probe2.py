import numpy as np, pandas as pd, os
ROOT = r'C:/Users/adity/Downloads/Enveda'
POOL = f'{ROOT}/ext/ahmedberatozer__casmi26-v2-pool'
fp = np.load(f'{POOL}/pool_fp.npy', mmap_mode='r')
print('pool_fp', fp.shape, fp.dtype, fp[:3, :8])
fb = np.load(f'{POOL}/fp_bits.npy')
print('fp_bits', fb, fb.shape, fb.dtype)
P = pd.read_parquet(f'{POOL}/pool_meta.parquet')
print(P.shape, list(P.columns))
print(P.head(3).to_string())
print(P.src.value_counts().head(10).to_dict())
print('mass sorted', bool(np.all(np.diff(P.mass.values[:20000]) >= 0)))
print(P.dtypes.to_dict())
