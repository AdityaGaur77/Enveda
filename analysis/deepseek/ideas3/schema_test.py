import pyarrow.parquet as pq, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
f = pq.ParquetFile(r"C:/Users/adity/Downloads/Enveda/data/test.parquet")
print(f.schema_arrow)
print("rows", f.metadata.num_rows)
t = f.read().to_pandas()
print(t.head(3).to_string()[:1500])
print("ids", t.shape)
