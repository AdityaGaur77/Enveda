import pandas as pd

WORK = r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work"
q = pd.concat([pd.read_parquet(WORK + "/r5_queries2.parquet"),
               pd.read_parquet(WORK + "/r5_queries2_extra.parquet")], ignore_index=True)
q = q.drop_duplicates("key", keep="last")
tr = pd.read_parquet(WORK + "/r5_train_scorekeys.parquet")
train_raw = set(tr.inchikey14.astype(str))
train_can = set(tr.skey.astype(str)) - {""}
q["leak"] = q.key.astype(str).isin(train_raw) | q.truth_skey.astype(str).isin(train_can)
scored = set(open(WORK + "/r5_keys150.txt").read().split()) | set(open(WORK + "/r5_keys_extra.txt").read().split())
c = q[q.key.astype(str).isin(scored) & (~q.leak) & q.truth_in]
deep = c[c.pool >= 1000].sort_values("pool").head(24)
open(WORK + "/r5_deep1000_keys.txt", "w").write("\n".join(deep.key.astype(str)))
print("deep1000", len(deep), "pool min %d median %d max %d" % (deep.pool.min(), deep.pool.median(), deep.pool.max()))
print("available clean >=1000:", len(c[c.pool >= 1000]))
