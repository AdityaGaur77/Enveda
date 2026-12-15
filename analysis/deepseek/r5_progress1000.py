import os, pandas as pd
W = r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/"
for f in ("r5_scores_1000.pkl", "r5_t_1000c.pkl"):
    p = W + f
    if os.path.exists(p):
        try:
            d = pd.read_pickle(p)
            print(f, "rows", len(d["rows"]), "wall min %.0f" % (d["meta"]["wall"] / 60.0))
        except Exception as e:
            print(f, "busy", type(e).__name__)
    else:
        print(f, "missing")
