import io, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

P = r'C:\Users\adity\AppData\Local\Temp\opencode\np2\pool.parquet'
POP = r'C:\Users\adity\Downloads\Enveda\ext\dmitriigluzdov__casmi26-pubchem-popularity-prior\pool_popularity.csv'
print('schema', pq.read_schema(P).names)
d = pq.read_table(P, columns=['ik14', 'mass', 'formula', 'in_np', 'in_pubchem', 'n_syn']).to_pandas()
print('rows', len(d))
print('mass range', float(np.nanmin(d['mass'])), float(np.nanmax(d['mass'])))
for c in ('in_np', 'in_pubchem'):
    print(c, d[c].value_counts(dropna=False).head(4).to_dict())
print('n_syn quantiles', {q: float(pd.to_numeric(d['n_syn'], errors='coerce').quantile(q)) for q in (0.5, 0.9, 0.99)})

pop = pd.read_csv(POP, usecols=['inchikey14'])
pop['inchikey14'] = pop['inchikey14'].astype(str)
pool_keys = set(pop['inchikey14'])
d['ik14'] = d['ik14'].astype(str).str[:14]
d = d.drop_duplicates('ik14')
extra = ~d['ik14'].isin(pool_keys)
m = pd.to_numeric(d['mass'], errors='coerce')
rng = extra & (m >= 157) & (m <= 1159)
np_flag = pd.to_numeric(d['in_np'], errors='coerce').fillna(0) > 0

print(f'\nunique {len(d)} | not in our 710k pool {int(extra.sum())} | not in pool and in mass range {int(rng.sum())}')
print(f'  ... of those flagged in_np: {int((rng & np_flag).sum())}')

for label, mask in (('all extras', rng), ('NP extras only', rng & np_flag)):
    ms = np.sort(m[mask].values)
    print(f'\n{label}: {len(ms)} structures')
    for t in (250, 350, 500, 700, 900):
        n = int(np.searchsorted(ms, t * 1.00001) - np.searchsorted(ms, t * 0.99999))
        print(f'   at {t:4} Da: {n:5} candidates in a 10 ppm window')
