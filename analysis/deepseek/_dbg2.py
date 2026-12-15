import sys, io, os, pandas as pd
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
from rdkit import Chem, RDLogger
RDLogger.DisableLog('rdApp.*')
R = r'C:\Users\adity\Downloads\Enveda'
CACHE_P = r'C:\Users\adity\AppData\Local\Temp\opencode\ik_cache.csv'
c = pd.read_csv(CACHE_P, dtype=str, keep_default_na=False)
print(c.columns.tolist(), c.shape)
print(c.head(3).to_string())
print('empty ik14 in cache:', int((c.ik14 == '').sum()), 'of', len(c))
cache = dict(zip(c.smiles, c.ik14))
print('QCTQNXJUUXYSRK smiles cached?', cache.get('CN(Cc1ncccc1C(=O)O)CC1(c2ccc(Br)cc2)CC1'))
