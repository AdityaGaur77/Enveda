import pyarrow.parquet as pq, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
f = pq.ParquetFile(r"C:/Users/adity/Downloads/Enveda/data/train.parquet")
print(f.schema_arrow)
print("rows", f.metadata.num_rows)
