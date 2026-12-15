"""Final column audit for big_isomer.md: what the hidden test carries, what the 0.511 code reads."""
import io
import json

import pandas as pd

import pyarrow.parquet as pq

ROOT = r'C:\Users\adity\Downloads\Enveda'

nb = json.load(io.open(ROOT + r'\kaggle\a511-nist\casmi26-a511-nist.ipynb', encoding='utf-8'))
code = '\n'.join(''.join(c['source']) for c in nb['cells'] if c['cell_type'] == 'code')

te = pq.ParquetFile(ROOT + r'\data\test.parquet')
tr = pq.ParquetFile(ROOT + r'\data\train.parquet')
print('test columns :', te.schema_arrow.names)
print('train columns:', tr.schema_arrow.names)

print('\nmentions of each test column in the notebook code (%d chars):' % len(code))
for c in te.schema_arrow.names:
    n = code.count(c)
    print('  %-30s %4d   %s' % (c, n, 'USED' if n else 'never read'))

t = pd.read_parquet(ROOT + r'\data\test.parquet')
print('\nrows %d, molecules %d, spectra/molecule median %d' % (
    len(t), t.molecule_id.nunique(), t.groupby('molecule_id').size().median()))
print('test columns with a NaN:', {c: int(t[c].isna().sum()) for c in t.columns if t[c].isna().any()})
print('instrument_type:', t.instrument_type.unique().tolist())
print('\nsearch for ion-mobility / retention style columns anywhere in test+train:')
for want in ('ccs', 'drift', 'mobility', 'retention', 'rt', 'rrt', 'tims', 'scan'):
    hits = [c for c in list(te.schema_arrow.names) + list(tr.schema_arrow.names) if want in c.lower()]
    print('  %-9s %s' % (want, hits or '-'))
