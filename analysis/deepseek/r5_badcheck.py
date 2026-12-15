import pandas as pd, json
W = r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/"
q = pd.read_parquet(W + "r5_queries2_all.parquet")
bad = set(l.strip().split()[0] for l in open(W + "r5_leak_bad.txt") if l.strip())
print("bad", len(bad), "of which in q", q.key.isin(bad).sum())
clean = q[~q.key.isin(bad)]
print("clean", len(clean), "truth_in", int(clean.truth_in.sum()), "pool>0", int((clean.pool > 0).sum()))
print("clean truth_in rate %.4f" % (clean.truth_in.mean(),))
print("clean pool>0 truth", int(clean[clean.pool > 0].truth_in.sum()), "/", int((clean.pool > 0).sum()))
badq = q[q.key.isin(bad)]
print("leaky truth_in", int(badq.truth_in.sum()), "of", len(badq))
A = json.load(open(W + "r5_analysis_300_all.json"))
qks = set(r["qk"] for r in A["per_q"])
print("clean rows absent from analysis", int((~clean.key.isin(qks)).sum()))
print(clean[~clean.key.isin(qks)][["key", "pool", "truth_in"]].to_string())
print("analysis truth", sum(r["truth_in"] for r in A["per_q"]))
# first-300 truth: from 300_all per_q truth_in 78/151
