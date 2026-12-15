import numpy as np, pandas as pd

WORK = r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work"
q = pd.read_parquet(WORK + "/r5_queries2.parquet")
tr = pd.read_parquet(WORK + "/r5_train_scorekeys.parquet")
train_raw = set(tr.inchikey14.astype(str))
train_can = set(tr.skey.astype(str)) - {""}
q["leak"] = q.key.astype(str).isin(train_raw) | q.truth_skey.astype(str).isin(train_can) | (q.truth_skey.astype(str) == "")
sel = set(open(WORK + "/r5_keys150.txt").read().split())
s = q[q.key.astype(str).isin(sel)]
print("scored set", len(s), "leaked", int(s.leak.sum()), "clean", int((~s.leak).sum()))
c = s[~s.leak]
for d in (100, 300, 1000):
    print("clean with pool >=", d, int((c.pool >= d).sum()), " truth_in", int(((c.pool >= d) & c.truth_in).sum()))
print("clean pool median", c.pool.median(), ">=300 median", c[c.pool >= 300].pool.median())
open(WORK + "/r5_leak_scored.txt", "w").write("\n".join(s[s.leak].key.astype(str)))
c[["key", "truth_skey", "formula", "pool", "truth_in"]].to_parquet(WORK + "/r5_clean150.parquet")
