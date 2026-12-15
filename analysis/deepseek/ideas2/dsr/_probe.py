import pandas as pd, sys, glob
sys.stdout.reconfigure(encoding='utf-8')
p = 'analysis/deepseek/work/iso75_pairs.parquet'
df = pd.read_parquet(p)
print(df.shape, list(df.columns))
print(df.head(3).T.to_string()[:3000])
import pyarrow.parquet as pq
f = pq.ParquetFile('data/train.parquet')
print('train cols:', f.schema_arrow.names)
print('train rows:', f.metadata.num_rows)
t = next(f.iter_batches(batch_size=5))
print(t.to_pandas().T.to_string()[:4000])
