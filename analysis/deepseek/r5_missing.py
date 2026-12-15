import pandas as pd, json
W = r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/"
q = pd.read_parquet(W + "r5_queries2_all.parquet")
leak = set(l.split()[0] for l in open(W + "r5_leak_scored.txt") if l.strip())
A = json.load(open(W + "r5_analysis_300_all.json"))
qks = set(r["qk"] for r in A["per_q"])
clean_pooled = q[(q.pool > 0) & (~q.key.isin(leak))]
missing = clean_pooled[~clean_pooled.key.isin(qks)]
print("clean pooled", len(clean_pooled), "in analysis", int(clean_pooled.key.isin(qks).sum()), "missing", len(missing))
print(missing[["key", "formula", "pool", "truth_in", "adduct", "n_spec"]])
print("missing truth", int(missing.truth_in.sum()))
