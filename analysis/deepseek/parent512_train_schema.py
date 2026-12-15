import pyarrow.parquet as pq
from pathlib import Path

f = pq.ParquetFile(r"data/train.parquet")
print("rows", f.metadata.num_rows)
print("cols", f.schema_arrow.names)
