import json
from pathlib import Path

import numpy as np
import pandas as pd

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")


def m(r):
    r = np.asarray(r, float)
    return np.where(r <= 5, 1 / (2 * np.maximum(r, 1)), 0.0)


d = json.loads((W / "analog_deployed_w4.json").read_text())
df = pd.DataFrame(d["rows"]).set_index("key")
print(df.columns.tolist())
base = df.rank_model.astype(float)
arm = df.rank_m5_amean.astype(float)
delta = m(arm) - m(base)
print("\nwarm n", len(df), "base mrr5", m(base).mean().round(5), "arm mrr5", m(arm).mean().round(5),
      "delta", delta.mean().round(5))
print("harm (<0)", int((delta < 0).sum()), "gain (>0)", int((delta > 0).sum()), "flat", int((delta == 0).sum()))
print("delta sum", delta.sum().round(4), "min", delta.min().round(4), "max", delta.max().round(4))
print("\ntop1 modcos of kept neighbour quantiles:",
      df.truth_top1_modcos.quantile([0, .1, .25, .5, .75, .9, 1]).round(3).to_dict())
print("n_analog counts:", df.n_analog.value_counts().sort_index().to_dict())
print("\nrank_model distribution:", df.rank_model.value_counts().sort_index().head(12).to_dict())
print("rank_model >5:", int((base > 5).sum()), "<=5:", int((base <= 5).sum()))
print("\nthreshold table on top1 (warm, all always-on):")
for t in (0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95):
    g = df.truth_top1_modcos >= t
    print(f"  top1>={t:.2f} n={int(g.sum()):3d} gain={delta[g].mean():+.4f} harm={int((delta[g] < 0).sum())}")
