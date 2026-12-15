import pyarrow.parquet as pq

for name in ["test", "train"]:
    p = rf"C:\Users\adity\Downloads\Enveda\data\{name}.parquet"
    f = pq.ParquetFile(p)
    print("=====", name, f.metadata.num_rows)
    print(f.schema_arrow)
