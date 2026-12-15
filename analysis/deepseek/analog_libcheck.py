import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
L = np.load(ROOT / 'work/siteloc/lib.npz')
print(L.files)
for k in L.files:
    a = L[k]
    print(k, a.shape, a.dtype)
K = pd.read_parquet(ROOT / 'work/siteloc/keys.parquet')
print('keys', len(K), 'smiles non-null', K.smiles.notna().mean())
print(K.head(3).to_string())
print('adduct counts', np.bincount(L['adduct']))
print('inst counts', np.bincount(L['inst']))
print('prec range', L['prec'].min(), L['prec'].max())
off = L['off']
print('peaks per spec', np.diff(off).min(), np.median(np.diff(off)), np.diff(off).max())
