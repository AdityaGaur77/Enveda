import numpy as np
import pandas as pd

p = pd.read_parquet(r"analysis/deepseek/work/an_self2/pairs.parquet")
print("pairs", len(p), "max", float(p.cos.max()))
for t in (0.5, 0.6, 0.7, 0.8):
    s = p[p.cos >= t]
    print(t, "pairs", len(s), "directed", 2 * len(s),
          "targets", len(set(s.a.astype(str)) | set(s.b.astype(str))))
r = pd.read_parquet(r"analysis/deepseek/work/an_self2/ranks.parquet")
a = "pseudo|max|allow|t0.70|none0.00"
b = "oracle|max|allow|t0.70|none0.00"
print("pseudo==oracle exact", np.array_equal(r[a].values, r[b].values))
c = "train+pseudo|sum|allow|t0.60|none0.00"
d = "train|sum|allow|t0.00|none0.00"
print("train+pseudo sum == train sum exact", np.array_equal(r[c].values, r[d].values))
