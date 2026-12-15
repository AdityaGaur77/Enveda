import pandas as pd, json, os

def show(path, n=5):
    print("=" * 20, path)
    if not os.path.exists(path):
        print("MISSING")
        return None
    x = pd.read_parquet(path)
    print("shape", x.shape)
    print("cols", x.columns.tolist())
    print(x.head(n).to_string())
    return x

b = show("work/hardbench/bench_hard.parquet")
r = show("work/hardbench/baseline_ranks.parquet")
m = show("work/hardbench/bench_hard_mols.parquet")

for p in ["data/train.parquet", "data/test.parquet"]:
    import pyarrow.parquet as pq
    f = pq.ParquetFile(p)
    print("=" * 20, p, "rows", f.metadata.num_rows)
    print(f.schema_arrow)
