import pandas as pd
for f in ['data/enveda-180-filtered.parquet']:
    d = pd.read_parquet(f)
    print(f, d.shape)
    print(d.columns.tolist())
    print(d.head(2).to_string()[:1500])
    print()
