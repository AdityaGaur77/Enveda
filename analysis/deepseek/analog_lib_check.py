import numpy as np, pandas as pd, json
from pathlib import Path
ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
L = np.load(ROOT / 'work/siteloc/lib.npz')
print({k: (L[k].shape, str(L[k].dtype)) for k in L.files})
print('spectra', len(L['key']), 'keys', len(set(L['key'].tolist())))
K = pd.read_parquet(ROOT / 'work/siteloc/keys.parquet')
print('keys.parquet', K.shape, K.columns.tolist(), 'null smiles', K.smiles.isna().sum())
AD = ['[M+H]+', '[M-H]-', '[M+Na]+', '[M+NH4]+', '[M+CH2O2-H]-', '[M+K]+', '[M-H2O+H]+', '[M+Cl]-', '[M-2H2O+H]+', '[M-H2O-H]-']
import collections
print('adduct counts', {AD[k]: v for k, v in sorted(collections.Counter(L['adduct'].tolist()).items())})
pop = pd.read_parquet(ROOT / 'analysis/deepseek/work/big_depth_population.parquet')
loc = {k: i for i, k in enumerate(K.key.astype(str))}
print('pop keys with a library key', sum(1 for k in pop.key.astype(str) if k in loc), '/', len(pop))
sp = pd.read_parquet(ROOT / 'analysis/deepseek/work/big_depth_tims_spectra.parquet')
print('query adducts', sp.adduct.value_counts().to_dict())
print('query keys', sp.inchikey14.nunique())
print('inst codes', json.load(open(ROOT / 'work/siteloc/inst_codes.json')))
