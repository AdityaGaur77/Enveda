import pandas as pd, numpy as np
d = pd.read_parquet('data/enveda-180-filtered.parquet', columns=['pepmass','adduct','num_peaks','inchikey','instrument'])
p = pd.to_numeric(d.pepmass, errors='coerce')
print(d.shape, p.notna().sum())
sel = d[(p>375.0)&(p<375.15)]
print('near', len(sel))
print(sel.head(20).to_string())
