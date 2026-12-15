import pandas as pd, pyarrow.parquet as pq
for p in ["work/hardbench/bench_hard_spec.parquet", "work/hardbench/bench_hard_spectra.parquet"]:
    f = pq.ParquetFile(p)
    print("=" * 20, p, "rows", f.metadata.num_rows)
    print(f.schema_arrow)
    x = pd.read_parquet(p)
    print(x.head(2).to_string()[:2000])
