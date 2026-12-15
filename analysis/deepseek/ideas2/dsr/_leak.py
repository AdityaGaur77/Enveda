import sys, glob, os
import pandas as pd, numpy as np, pyarrow.parquet as pq
sys.stdout.reconfigure(encoding='utf-8')

# judge molecules (all 234) and their truth / rank-1 structures
rows = []
for d in sorted(glob.glob('work/out_v69-fair*')):
    f = os.path.join(d, 'rank_rows.parquet')
    if os.path.exists(f):
        rows.append(pd.read_parquet(f)[['mid', 'smiles', 'key', 'is_truth', 'final_rank']])
R = pd.concat(rows, ignore_index=True)
print('judge rows', len(R), 'mids', R.mid.nunique())

truth = R[R.is_truth == 1].drop_duplicates('mid')
r1 = R[R.final_rank == 1].drop_duplicates('mid')
print('truth keys', truth.key.nunique(), 'r1 keys', r1.key.nunique())

# train corpus keys
keyset = set()
pf = pq.ParquetFile('data/train.parquet')
for b in pf.iter_batches(columns=['inchikey14', 'ingest_lib'], batch_size=300000):
    ks = b.column(0).to_pylist(); libs = b.column(1).to_pylist()
    for k, lib in zip(ks, libs):
        if lib != 'enveda-180':
            keyset.add(k)
print('train (non-enveda-180) keys', len(keyset))

for name, d in [('truth', truth), ('rank1', r1)]:
    k = d.key.astype(str).str[:14]
    hit = k.isin(keyset)
    print(f'{name}: in-train {hit.sum()}/{len(k)} = {hit.mean():.3f}')

# also: is truth ever in enveda-180 (the visible test duplicate)?
e180 = set()
for b in pf.iter_batches(columns=['inchikey14', 'ingest_lib'], batch_size=300000):
    ks = b.column(0).to_pylist(); libs = b.column(1).to_pylist()
    for k, lib in zip(ks, libs):
        if lib == 'enveda-180':
            e180.add(k)
for name, d in [('truth', truth), ('rank1', r1)]:
    k = d.key.astype(str).str[:14]
    print(f'{name}: in enveda-180 {k.isin(e180).sum()}/{len(k)}')
