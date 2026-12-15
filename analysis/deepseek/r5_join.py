import pandas as pd, json
W = r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/"
q = pd.read_parquet(W + "r5_queries2_all.parquet")
A = json.load(open(W + "r5_analysis_300_all.json"))
qks = [r["qk"] for r in A["per_q"]]
print("per_q", len(qks), "in q", sum(k in set(q.key) for k in qks), "not in q", [k for k in qks if k not in set(q.key)][:5])
sub = q[q.key.isin(qks)]
print("joined rows", len(sub), "truth_in", int(sub.truth_in.sum()), "median pool", sub.pool.median())
print("truth in full pool among analysed:", int(sub.truth_in.sum()), "/", len(sub))
deep = json.load(open(W + "r5_analysis_300_deepall.json"))
dk = [r["qk"] for r in deep["per_q"]]
ds = q[q.key.isin(dk)]
print("deep joined", len(ds), "truth", int(ds.truth_in.sum()), "median pool", ds.pool.median(), "min pool", ds.pool.min())
