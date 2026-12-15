import pandas as pd
c = pd.read_parquet(r"ext/yangkuangou__coconut-2026-10-casmi26-keys/coconut_casmi26_keys.parquet")
print(c.shape, list(c.columns))
print(c.head(3).to_string()[:800])
l = pd.read_parquet(r"ext/lotus/lotus_ik14_counts.parquet")
print(l.shape, list(l.columns), l.index[:3].tolist(), l.index.dtype)
