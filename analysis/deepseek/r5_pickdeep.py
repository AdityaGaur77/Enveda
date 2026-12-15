import numpy as np, pandas as pd

WORK = r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work"
q = pd.read_parquet(WORK + "/r5_queries2.parquet")
tr = pd.read_parquet(WORK + "/r5_train_scorekeys.parquet")
train_raw = set(tr.inchikey14.astype(str))
train_can = set(tr.skey.astype(str)) - {""}
q["leak"] = q.key.astype(str).isin(train_raw) | q.truth_skey.astype(str).isin(train_can)
sel = set(open(WORK + "/r5_keys150.txt").read().split())
c = q[q.key.astype(str).isin(sel) & (~q.leak)]
deep = c[(c.pool >= 1000) & c.truth_in].sort_values("pool").head(24)
open(WORK + "/r5_deep_keys.txt", "w").write("\n".join(deep.key.astype(str)))
print("deep", len(deep), "pool min %d median %d max %d" % (deep.pool.min(), deep.pool.median(), deep.pool.max()))
print("candidate deep pool (all clean >=1000):", int((c.pool >= 1000).sum()), "truth_in", int(((c.pool >= 1000) & c.truth_in).sum()))
