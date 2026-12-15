import numpy as np, pandas as pd
WORK = r"C:/Users/adity/Downloads/Enveda/analysis/deepseek/work"
q = pd.read_parquet(WORK + "/r5_queries2.parquet")
q = q[q.pool >= 2].reset_index(drop=True)
rng = np.random.default_rng(2026)
sel = q.iloc[sorted(rng.choice(len(q), min(150, len(q)), replace=False))]
open(WORK + "/r5_keys150.txt", "w").write("\n".join(sel.key.astype(str)))
print("selected", len(sel), "pool median", sel.pool.median(), ">=1000:", int((sel.pool >= 1000).sum()),
      ">=300:", int((sel.pool >= 300).sum()), "truth_in", int(sel.truth_in.sum()))
deep = sel[sel.pool >= 1000].sort_values("pool").head(24)
open(WORK + "/r5_keys_deep.txt", "w").write("\n".join(deep.key.astype(str)))
print("deep subset", len(deep), "pool median", deep.pool.median())
