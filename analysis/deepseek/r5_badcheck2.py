import pandas as pd, json
W = r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/"
q = pd.read_parquet(W + "r5_queries2_all.parquet")
bad = set(l.strip().split()[0] for l in open(W + "r5_leak_bad.txt") if l.strip())
leak_scored = set(l.strip().split()[0] for l in open(W + "r5_leak_scored.txt") if l.strip())
A = json.load(open(W + "r5_analysis_300_all.json"))
qks = set(r["qk"] for r in A["per_q"])
print("analysis qk in bad39:", len(qks & bad), "in leak_scored34:", len(qks & leak_scored))
print("leak_scored subset of bad?", leak_scored <= bad)
print("bad not in analysis:", sorted(bad - qks)[:5], len(bad - qks))
print("bad in analysis:", sorted(bad & qks)[:5])
print("analysis qk not in q200:", len(qks - set(q.key)))
