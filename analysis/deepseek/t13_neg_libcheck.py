"""T13_NEG step 3a: are the 11 neg-only r5 keys / truths present in the analog library (data/train.parquet)?"""
import sys
from pathlib import Path
import pandas as pd
import pyarrow.parquet as pq

R = Path(r'C:/Users/adity/Downloads/Enveda')
W = R / 'analysis/deepseek/work'
clean = pd.read_parquet(W / 'r5_clean150.parquet')
sp = pd.read_parquet(W / 'r5_spectra.parquet')
sp['key'] = sp.key.astype(str)
cleankeys = set(clean.key.astype(str))
sp = sp[sp.key.isin(cleankeys)]
neg = sorted(q for q, g in sp.groupby('key')
             if all(str(p).strip().lower()[:1] in ('n', '-') for p in g.pol.astype(str)))
print('neg keys', len(neg))
tr = clean.set_index('key')
truth = {q: str(tr.loc[q, 'truth_skey']) for q in neg}
allk = sorted(set(neg) | set(truth.values()))
print('lookup', len(allk))
pf = pq.ParquetFile(R / 'data/train.parquet')
print('row groups', pf.num_row_groups, 'schema', pf.schema_arrow.names[:12])
found = set()
for g in range(pf.num_row_groups):
    d = pf.read_row_group(g, columns=['ingest_lib', 'inchikey14']).to_pandas()
    hit = d[d.inchikey14.astype(str).isin(allk)]
    if len(hit):
        for k, lib in zip(hit.inchikey14.astype(str), hit.ingest_lib.astype(str)):
            found.add((k, lib))
print('hits', len(found))
for q in neg:
    t = truth[q]
    print(q, 'inlib', any(k == q for k, _ in found), 'truth_inlib', any(k == t for k, _ in found),
          'libs', sorted({lib for k, lib in found if k in (q, t)})[:5])
