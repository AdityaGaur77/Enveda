import pandas as pd
W = r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/"
q = pd.read_parquet(W + "r5_queries2_all.parquet")
s = pd.read_parquet(W + "r5_spectra.parquet")
print("spectra", len(s))
print(s.instrument.value_counts().to_dict())
print(s.adduct.value_counts().to_dict())
print("queries", len(q))
print(q.instrument.value_counts().to_dict())
print(q.adduct.value_counts().to_dict())
# per analysed population
import json
A = json.load(open(W + "r5_analysis_300_all.json"))
qks = set(r["qk"] for r in A["per_q"])
qa = q[q.key.isin(qks)]
print("analysed", len(qa), qa.instrument.value_counts().to_dict(), qa.adduct.value_counts().to_dict())
print("analysed spectra rows", int(s.key.isin(qks).sum()))
sa = s[s.key.isin(qks)]
print("analysed spectra instruments", sa.instrument.value_counts().to_dict(), sa.adduct.value_counts().to_dict())
