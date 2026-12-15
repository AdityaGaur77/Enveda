import pyarrow.parquet as pq
p = r"C:\Users\adity\Downloads\Enveda\data\train.parquet"
f = pq.ParquetFile(p)
print("rows", f.metadata.num_rows, "rowgroups", f.metadata.num_row_groups)
print(f.schema_arrow)
t = f.read_row_group(0)
print(t.slice(0, 2).to_pylist()[0].keys() if False else t.num_rows)
for name in t.column_names:
    col = t.column(name)
    print(name, col.type)
    # print first value truncated
    v = col[0].as_py()
    s = repr(v)
    print("   ", s[:300])
