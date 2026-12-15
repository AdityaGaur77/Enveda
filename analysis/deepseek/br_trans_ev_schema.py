import pandas as pd
p = 'work/out_gnet/frozen_candidate_evidence.parquet'
d = pd.read_parquet(p)
print(d.shape)
print(list(d.columns))
print(d.head(3).to_string()[:2000])
for c in d.columns:
    if d[c].dtype == object and d[c].map(type).eq(str).all():
        print(c, d[c].nunique(), d[c].dropna().head(3).tolist())
