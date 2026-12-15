import pandas as pd, pyarrow.parquet as pq
R = r"C:/Users/adity/Downloads/Enveda"
WORK = R + "/analysis/deepseek/work"
t = pq.read_table(R + "/data/train.parquet", columns=["inchikey14"])
train = set(pd.unique(t.column("inchikey14").to_pandas().astype(str)))
q = pd.read_parquet(WORK + "/r5_queries2.parquet")
q["raw_in_train"] = q.key.astype(str).isin(train)
q["canon_in_train"] = q.truth_skey.astype(str).isin(train)
print("queries", len(q), "raw in train", int(q.raw_in_train.sum()), "canonical in train", int(q.canon_in_train.sum()))
bad = q[q.raw_in_train | q.canon_in_train]
print(bad[["key", "truth_skey", "raw_in_train", "canon_in_train"]].to_string())
sel = set(open(WORK + "/r5_keys150.txt").read().split())
print("in the scored 150:", int(bad.key.astype(str).isin(sel).sum()))
bad[["key"]].to_csv(WORK + "/r5_leak_bad.txt", index=False, header=False)
