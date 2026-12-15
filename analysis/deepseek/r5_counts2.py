import pandas as pd
W = r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/"
q = pd.read_parquet(W + "r5_queries2_all.parquet")
leak = set(l.split()[0] for l in open(W + "r5_leak_scored.txt") if l.strip())
print("rows", len(q), "pool>0", int((q.pool > 0).sum()), "truth_in", int(q.truth_in.sum()),
      "pool>=300", int((q.pool >= 300).sum()), "pool>=300 & truth_in", int(((q.pool >= 300) & q.truth_in).sum()))
q2 = q[q.pool > 0]
print("pool>0:", len(q2), "not leaked", int((~q2.key.isin(leak)).sum()))
q3 = q2[~q2.key.isin(leak)]
print("  of those truth_in", int(q3.truth_in.sum()))
print("pool>=300 & not leaked & pool>0:", int(((q3.pool >= 300)).sum()), "truth", int((q3[q3.pool >= 300].truth_in).sum()))
print("median pool all", q.pool.median(), "median pool>0", q2.pool.median())
import json
A = json.load(open(W + "r5_analysis_300_all.json"))
print("300_all n", len(A["per_q"]), "truth", sum(r["truth_in"] for r in A["per_q"]))
B = json.load(open(W + "r5_analysis_300_deepall.json"))
print("deepall n", len(B["per_q"]), "truth", sum(r["truth_in"] for r in B["per_q"]))
