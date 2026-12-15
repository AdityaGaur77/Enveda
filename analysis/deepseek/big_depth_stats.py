from pathlib import Path
import json
import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
d = json.loads((ROOT / "analysis/deepseek/work/big_depth_bench.json").read_text())
df = pd.DataFrame(d["rows"])
print("t_fp mean", df.t_fp.mean(), "t_model mean", df.t_model.mean(), "secs mean", df.secs.mean())
print("rows/molecule", df.n_rows.mean(), "keys/molecule", df.n_unique.mean())
print("throughput_ms_per_row_8w", 122.0 * 8 / df.n_rows.sum() * 1000)
for col in ["rank_pop", "rank_model", "rank_blend"]:
    r = df[col].astype(float)
    print(col, "median", r.median(), "top25", (r <= 25).mean(), "top60", (r <= 60).mean(),
          "top200", (r <= 200).mean(), "mrr25", (1 / r.where(r <= 25)).fillna(0).mean())
    # Wilson interval for top60
    p = (r <= 60).mean(); n = len(r); z = 1.96
    den = 1 + z*z/n; c = (p + z*z/(2*n))/den; h = z*np.sqrt(p*(1-p)/n + z*z/(4*n*n))/den
    print("  top60 ci", c-h, c+h)
q = 796/897
for col in ["rank_pop", "rank_model", "rank_blend"]:
    r = df[col].astype(float)
    mrr25 = (1 / r.where(r <= 25)).fillna(0).mean()
    print(col, "gain_0.4_q_mrr25", 0.4 * q * mrr25, "oracle", 0.4 * q)
# truth's score percentile under model conditional on top60 etc
print("top60 keys", df.loc[df.rank_blend <= 60, ["key", "rank_pop", "rank_model", "rank_blend"]].sort_values("rank_blend").to_string(index=False))
