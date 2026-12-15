import pyarrow.parquet as pq

pf = pq.ParquetFile('data/train.parquet')
print('rows', pf.metadata.num_rows)
print('cols', pf.schema_arrow.names)
print(pf.schema_arrow)
