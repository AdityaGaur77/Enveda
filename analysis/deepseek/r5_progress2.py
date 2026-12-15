import pandas as pd
for f in ("r5_scores_300_extra.pkl",):
    try:
        d = pd.read_pickle(r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/" + f)
        print(f, "rows", len(d["rows"]), "wall min %.0f" % (d["meta"]["wall"] / 60.0),
              "n_done", d["meta"].get("n_done"))
    except Exception as e:
        print(f, "read failed", e)
