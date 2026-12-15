import numpy as np
import pandas as pd

r = pd.read_parquet(r"analysis/deepseek/work/an_self2/ranks.parquet")
for agg in ("max", "sum"):
    for t in ("0.50", "0.60", "0.70"):
        a = f"pseudo|{agg}|allow|t{t}|none0.00"
        b = f"oracle|{agg}|allow|t{t}|none0.00"
        print(agg, t, "identical" if np.array_equal(r[a].values, r[b].values) else "DIFFER",
              int((r[a].values != r[b].values).sum()))
