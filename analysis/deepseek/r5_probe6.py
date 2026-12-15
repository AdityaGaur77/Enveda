import pandas as pd
d = pd.read_pickle(r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/r5_t_2x8.pkl")
print(d["meta"])
for r in d["rows"]:
    print(r["qk"], len(r["keys"]), r.get("n"))
