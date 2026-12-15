import sys, pandas as pd
f = r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/r5_scores_300.pkl"
try:
    d = pd.read_pickle(f)
    print("rows", len(d["rows"]), "wall min %.1f" % (d["meta"]["wall"] / 60.0),
          "per query %.1f s" % d["meta"]["per_query"])
    print("done keys:", " ".join(r["qk"] for r in d["rows"]))
except Exception as e:
    print("read failed:", e)
