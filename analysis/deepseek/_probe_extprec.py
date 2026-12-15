import json, numpy as np, pandas as pd, pyarrow.parquet as pq

m = pd.read_parquet(r"ext/extlib2/ext2_meta.parquet")
print("ext2 meta shape", m.shape)
print("cols", list(m.columns))
print(m.head(3).to_string()[:2000])
print("source counts")
for c in m.columns:
    if m[c].dtype == object:
        vc = m[c].astype(str).value_counts().head(12)
        print("--", c, dict(vc))
print(open(r"ext/extlib2/ext2_summary.json").read())
print(open(r"ext/extlib2/build_log.txt").read()[:1500])

sch = pq.ParquetFile(r"data/train.parquet").schema_arrow
print("train cols:", sch)
print("train rows:", pq.ParquetFile(r"data/train.parquet").metadata.num_rows)
