"""Is the local data/test.parquet the competition test set, and what are the other data files?

- inspect data/enveda-CASMI26-molecule-id-mass-spectra.zip (listing + small head)
- inspect data/enveda-180-filtered.parquet
- check whether the filtered file excludes the enveda-180 train rows that duplicate the test
"""
import pathlib, zipfile, json
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = pathlib.Path(__file__).resolve().parents[2]
D = ROOT / 'data'

z = D / 'enveda-CASMI26-molecule-id-mass-spectra.zip'
print('zip exists', z.exists(), z.stat().st_size if z.exists() else '')
if z.exists():
    with zipfile.ZipFile(z) as zf:
        names = zf.namelist()
        print('zip entries:', len(names))
        for n in names[:25]:
            print('   ', n, zf.getinfo(n).file_size)
        # head of the first small text member
        for n in names:
            if n.lower().endswith(('.csv', '.tsv', '.txt', '.json')):
                with zf.open(n) as f:
                    head = f.read(1200)
                print(f'\n--- head of {n} ---')
                print(head.decode('utf8', 'replace')[:1200])
                break

print('\n--- enveda-180-filtered.parquet ---')
p = D / 'enveda-180-filtered.parquet'
print('size', p.stat().st_size)
pf = pq.ParquetFile(p)
print('rows', pf.metadata.num_rows, 'cols', pf.schema_arrow.names)
t = pd.read_parquet(p)
print(t.head(3).to_string())
