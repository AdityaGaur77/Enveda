import pandas as pd

W = r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work"
q = pd.concat([pd.read_parquet(W + "/r5_queries2.parquet"),
               pd.read_parquet(W + "/r5_queries2_extra.parquet")], ignore_index=True)
q = q.drop_duplicates("key", keep="last")
q.to_parquet(W + "/r5_queries2_all.parquet")
c = pd.concat([pd.read_parquet(W + "/r5_pool_cands2.parquet"),
               pd.read_parquet(W + "/r5_pool_cands2_extra.parquet")], ignore_index=True)
c = c.drop_duplicates(["qk", "skey"], keep="first")
c.to_parquet(W + "/r5_pool_cands2_all.parquet")
print("queries", len(q), "cands", len(c))
