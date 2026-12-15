import pickle
import sys
from pathlib import Path
import numpy as np
import pandas as pd

R = Path(r'C:/Users/adity/Downloads/Enveda')
W = R / 'analysis/deepseek/work'
sys.path.insert(0, str(R / 'analysis/deepseek/p524_kaggle_out/analog_src'))
lib = pickle.loads((W / 't13_anlib.pkl').read_bytes())
codes = {v: k for k, v in lib.add_codes.items()}
cnt = pd.Series([codes[int(a)] for a in lib.adduct]).value_counts()
print('library spectra by adduct (top 20)')
print(cnt.head(20).to_string())
print('total', len(lib.adduct), 'negative-mode spectra',
      int(sum(v for k, v in cnt.items() if str(k).endswith('-'))))

sp = pd.read_parquet(W / 'r5_spectra.parquet')
sp['key'] = sp.key.astype(str)
clean = pd.read_parquet(W / 'r5_clean150.parquet')
sp = sp[sp.key.isin(set(clean.key.astype(str)))]
mode = sp.groupby('key').pol.apply(lambda s: sorted({str(x).strip().lower() for x in s}))
neg = [k for k, v in mode.items() if all(x[:1] in ('n', '-') for x in v)]
pos = [k for k, v in mode.items() if all(x[:1] in ('p', '+') for x in v)]
g = sp.groupby('key').agg(n_peaks=('n_peaks', 'max'), adduct=('adduct', lambda s: sorted(set(s))))
print('\nneg-only query spectra:')
print(g.loc[neg].to_string())
print('\npos peak quantiles', np.percentile(sp[sp.key.isin(pos)].n_peaks, [10, 50, 90]))
print('neg peak quantiles', np.percentile(sp[sp.key.isin(neg)].n_peaks, [10, 50, 90]))
