import pyarrow.parquet as pq, pandas as pd
pf = pq.ParquetFile('data/train.parquet')
print('rows', pf.metadata.num_rows, 'groups', pf.metadata.num_row_groups)
d = pf.read(columns=['ingest_lib']).to_pandas()
print(d.ingest_lib.value_counts().to_string())
d2 = pf.read(columns=['instrument_type']).to_pandas()
print(d2.instrument_type.value_counts().to_string())
