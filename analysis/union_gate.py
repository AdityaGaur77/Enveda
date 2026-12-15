import io, os, sys
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
import numpy as np
import pandas as pd
from kaggle.api.kaggle_api_extended import KaggleApi

api = KaggleApi(); api.authenticate()
dst = r'C:\Users\adity\AppData\Local\Temp\opencode\np2'
os.makedirs(dst, exist_ok=True)
POP = r'C:\Users\adity\Downloads\Enveda\ext\dmitriigluzdov__casmi26-pubchem-popularity-prior\pool_popularity.csv'
pop = pd.read_csv(POP, usecols=['inchikey14', 'monoisotopic_mass'])
pop['inchikey14'] = pop['inchikey14'].astype(str)
pool_keys = set(pop['inchikey14'])
pm = np.sort(pop['monoisotopic_mass'].values)

for ref in ('n10705013/casmi26-union-pool', 'andribas404/enveda-casmi26-k2-pool'):
    print('=' * 14, ref)
    try:
        api.dataset_download_files(ref, path=dst, unzip=True, quiet=True)
    except Exception as e:
        print('  dl err', repr(e)[:200]); continue
    for root, _, files in os.walk(dst):
        for f in files:
            if not f.endswith('.parquet'):
                continue
            p = os.path.join(root, f)
            d = pd.read_parquet(p)
            print(' ', f, round(os.path.getsize(p) / 1e6, 1), 'MB', d.shape, d.columns.tolist()[:8])
            kcol = next((c for c in d.columns if c.lower() in ('inchikey14', 'ik14', 'inchikey')), None)
            mcol = next((c for c in d.columns if 'mass' in c.lower()), None)
            if kcol is None:
                print('   no key column'); continue
            d[kcol] = d[kcol].astype(str).str[:14]
            d = d.drop_duplicates(kcol)
            extra = ~d[kcol].isin(pool_keys)
            print(f'   unique {len(d)} | not in pool {int(extra.sum())} ({extra.mean():.3f})')
            if mcol:
                m = pd.to_numeric(d[mcol], errors='coerce')
                rng = extra & (m >= 157) & (m <= 1159)
                print(f'   not-in-pool within 157-1159 Da: {int(rng.sum())}')
                ms = np.sort(m[rng].values)
                for t in (250, 350, 500, 700):
                    n = int(np.searchsorted(ms, t * 1.00001) - np.searchsorted(ms, t * 0.99999))
                    print(f'     at {t} Da: {n} extra candidates in a 10 ppm window')
