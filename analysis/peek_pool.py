import io, sys, os, glob
import pandas as pd
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')

p = r'C:\Users\adity\Downloads\Enveda\ext\dmitriigluzdov__casmi26-pubchem-popularity-prior\pool_popularity.csv'
print(os.path.getsize(p) // 1024, 'KB')
with open(p, encoding='utf8', errors='replace') as f:
    for i, line in enumerate(f):
        print('  ', line.rstrip()[:160])
        if i >= 3:
            break

print('\ncolumns of train.parquet:')
import pyarrow.parquet as pq
print(pq.read_schema(r'C:\Users\adity\Downloads\Enveda\data\train.parquet').names)

print('\nsearching for any local pool table with SMILES...')
cands = []
for pat in ('**/*pool*.*parquet', '**/pool*.csv', '**/coconut*.*'):
    cands += glob.glob(os.path.join(r'C:\Users\adity\Downloads\Enveda', pat), recursive=True)
for c in sorted(set(cands), key=lambda x: -os.path.getsize(x))[:15]:
    print('  ', round(os.path.getsize(c) / 1e6, 1), 'MB', c)
