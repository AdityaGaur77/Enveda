"""Aggregate the v66 SIM shards (leak-free 0.51x pipeline simulation) into truth-rank buckets."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
OUT = ROOT / "analysis/deepseek/work/budget"
OUT.mkdir(parents=True, exist_ok=True)

rows, ranks, truth = [], [], []
for i in range(6):
    d = ROOT / f"work/out_v66-sim{i}"
    r = pd.read_parquet(d / "rank_rows.parquet")
    r["shard"] = i
    rows.append(r)
    s = pd.read_csv(d / "sim_ranks.csv")
    s["shard"] = i
    ranks.append(s)
    t = pd.read_csv(d / "sim_truth.csv")
    t["shard"] = i
    truth.append(t)

R = pd.concat(rows, ignore_index=True)
S = pd.concat(ranks, ignore_index=True)
T = pd.concat(truth, ignore_index=True)
print("rank_rows", R.shape, "sim_ranks", S.shape, "sim_truth", T.shape)
print("mids per shard", S.groupby("shard").mid.nunique().to_dict())
print("distinct mids total", S.mid.nunique(), "| duplicated across shards:", S.mid.duplicated().sum())
print("rank describe:\n", S["rank"].describe())
print("rank counts:\n", S["rank"].value_counts().sort_index().to_string())

R.to_parquet(OUT / "sim_rank_rows.parquet", index=False)
S.to_parquet(OUT / "sim_ranks.parquet", index=False)
T.to_parquet(OUT / "sim_truth.parquet", index=False)

# truth row inside rank_rows
tt = R[R.is_truth == 1]
print("\ntruth rows in rank_rows:", len(tt), "molecules", tt.mid.nunique())
print("truth final_rank vs sim_ranks agreement:",
      (tt.set_index(["mid", "shard"]).final_rank.sort_index()
       == S.set_index(["mid", "shard"])["rank"].sort_index()).mean())

# where is truth by fused_rank (pre-fusion) and final_rank (after ICE/rerank)?
for col in ("fused_rank", "final_rank", "sub_rank"):
    v = tt[col].astype(float)
    print(f"{col}: median {np.nanmedian(v):.0f}  <=1 {np.mean(v <= 1):.3f}  <=5 {np.mean(v <= 5):.3f}  "
          f"<=25 {np.mean(v <= 25):.3f}  >25 {np.mean(v > 25):.3f}  nan {np.isnan(v).mean():.3f}")

print("\nclass1/src (molecules):")
print(T.groupby(["src", "cls1"]).size().to_string())
print("\nMRR@25 by src/cls1:")
g = S.groupby(["src", "cls1"]).rr.agg(["size", "mean", lambda x: (x == 1).mean()])
g.columns = ["n", "mrr25", "top1"]
print(g.to_string())
