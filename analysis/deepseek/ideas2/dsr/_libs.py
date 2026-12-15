import sys, collections
import pyarrow.parquet as pq
sys.stdout.reconfigure(encoding='utf-8')
pf = pq.ParquetFile('data/train.parquet')
c = collections.Counter(); n = 0
for b in pf.iter_batches(columns=['ingest_lib'], batch_size=300000):
    c.update(b.column(0).to_pylist()); n += len(b)
print('rows', n)
for k, v in c.most_common(20):
    print(v, k)
