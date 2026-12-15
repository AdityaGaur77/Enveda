import pickle, json
from pathlib import Path
import pandas as pd

W = Path('analysis/deepseek/work')
df = pd.read_parquet(W/'r5_clean150.parquet')
print('clean150 cols', list(df.columns), df.shape)
print(df.head(3).to_string())
print('keys', df.key.nunique())

sp = pd.read_parquet(W/'r5_spectra.parquet')
print('\nspectra cols', list(sp.columns), sp.shape)
print(sp.head(3).to_string())
print('\npol counts', sp.pol.astype(str).value_counts().to_dict())
print('adduct counts', sp.adduct.astype(str).value_counts().to_dict())
print('unique keys in spectra', sp.key.astype(str).nunique())

d = pd.read_pickle(W/'r5_scores_300.pkl')
print('\nscores keys', type(d), d.keys() if isinstance(d, dict) else None)
rows = d['rows']
print('n rows', len(rows), 'row keys', list(rows[0].keys()))
print({k: (type(rows[0][k]).__name__, (len(rows[0][k]) if hasattr(rows[0][k],'__len__') else rows[0][k])) for k in rows[0]})
