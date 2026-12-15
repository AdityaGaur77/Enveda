import json
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
W = ROOT / 'analysis/deepseek/work'

pop = pd.read_parquet(W / 'big_depth_population.parquet')
sp = pd.read_parquet(W / 'big_depth_tims_spectra.parquet')
print('pop', len(pop), 'keys', pop.key.nunique())
print('spectra rows', len(sp), 'keys', sp.inchikey14.nunique())
print('adducts', sp.adduct.value_counts().to_dict())
print('modes', sp.ionization_mode.value_counts().to_dict())
print('spectra per key', sp.groupby('inchikey14').size().describe().to_dict())
print('n peaks', sp.ms2_mzs.map(len).describe().to_dict())

bench = json.loads((W / 'big_depth_bench.json').read_text())
df = pd.DataFrame(bench['rows'])
print('\nbench rows', len(df), 'errors', df.error.notna().sum() if 'error' in df else 0)
print(df[['n_rows', 'n_unique', 'rank_pop', 'rank_model', 'rank_blend']].describe().to_string())
print('truth present', df.rank_pop.notna().sum())

win = pd.read_parquet(W / 'big_depth_windows.parquet')
print('\nwindows found', win.found.sum(), 'rows total', win.n_rows.sum(), 'median', win.n_rows.median())

# quick look at train smiles coverage
tr = pd.read_parquet(ROOT / 'data/train.parquet', columns=['inchikey14', 'normalized_smiles', 'adduct'])
print('\ntrain rows', len(tr), 'keys', tr.inchikey14.nunique(), 'smiles non-null', tr.normalized_smiles.notna().mean())
print('adducts', tr.adduct.value_counts().head(10).to_dict())
qk = set(pop.key.astype(str))
print('query keys in train', len(qk & set(tr.inchikey14.astype(str))))
