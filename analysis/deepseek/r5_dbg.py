import pandas as pd
W = r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work"
a = pd.read_parquet(W + "/r5_extra_queries.parquet")
b = pd.read_parquet(W + "/r5_queries2_extra.parquet")
k = open(W + "/r5_keys_extra.txt").read().split()
print("extra_queries", len(a), "unique", a.key.nunique())
print("queries2_extra", len(b), "unique", b.key.nunique(), "dup rows", int(b.duplicated(["key"]).sum()))
print("keys_extra", len(k), "unique", len(set(k)))
print(b.head(3).to_string())
print(b.tail(3).to_string())
