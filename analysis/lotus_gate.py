import io, os, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
import numpy as np
import pandas as pd

LOT = r'C:\Users\adity\AppData\Local\Temp\opencode\np\candidates_lotus.parquet'
POP = r'C:\Users\adity\Downloads\Enveda\ext\dmitriigluzdov__casmi26-pubchem-popularity-prior\pool_popularity.csv'
lot = pd.read_parquet(LOT)
print('LOTUS rows', len(lot), 'unique IK14', lot['inchikey14'].nunique(),
      'mass range', round(lot['monoisotopic_mass'].min(), 2), round(lot['monoisotopic_mass'].max(), 2))
print(lot['source'].value_counts().to_dict())

pop = pd.read_csv(POP, usecols=['inchikey14', 'monoisotopic_mass'])
pop['inchikey14'] = pop['inchikey14'].astype(str)
pool_keys = set(pop['inchikey14'])
print('pool rows', len(pop), 'unique', len(pool_keys))

lot['inchikey14'] = lot['inchikey14'].astype(str)
lot = lot.drop_duplicates('inchikey14')
in_pool = lot['inchikey14'].isin(pool_keys)
print(f'\nLOTUS already in pool: {int(in_pool.sum())} ({in_pool.mean():.3f})')
print(f'LOTUS-only          : {int((~in_pool).sum())}')
m = lot['monoisotopic_mass']
rng = (~in_pool) & (m >= 157) & (m <= 1159)
print(f'LOTUS-only within the test mass range 157-1159: {int(rng.sum())}')
print('  mass quantiles of that set:', {q: round(float(m[rng].quantile(q)), 1) for q in (0.1, 0.5, 0.9)})

# how many candidates per molecule would a 10 ppm screen of the LOTUS-only set return?
sub = lot[rng].sort_values('monoisotopic_mass')
ms = sub['monoisotopic_mass'].values
for target in (200, 348, 500, 800):
    lo = np.searchsorted(ms, target * (1 - 10e-6))
    hi = np.searchsorted(ms, target * (1 + 10e-6))
    print(f'  a molecule at {target} Da sees {hi - lo} LOTUS-only candidates within 10 ppm')

# and the same for the whole pool, for scale
pm = np.sort(pop['monoisotopic_mass'].values)
print('pool candidates within 10 ppm at 348 Da:', int(np.searchsorted(pm, 348 * 1.00001) - np.searchsorted(pm, 348 * 0.99999)))
