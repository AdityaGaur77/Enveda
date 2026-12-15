import pathlib

import pandas as pd

OUT = pathlib.Path(r"C:\Users\adity\Downloads\Enveda") / "analysis/deepseek/work/budget"
S = pd.read_parquet(OUT / "sim_ranks.parquet")
T = pd.read_parquet(OUT / "sim_truth.parquet")
Rr = pd.read_parquet(OUT / "sim_rank_rows.parquet")

print("sim_ranks", S.shape, list(S.columns))
print(S.head(3).to_string())
print("\nsim_truth", T.shape, list(T.columns))
print(T.head(3).to_string())
print("\nrank_rows", Rr.shape, list(Rr.columns))
print(Rr.head(2).to_string())

print("\nabsent rows (rank<=0):")
print(S[S["rank"] <= 0].to_string())
print("\ntruth rows for those mids:")
ab = S.loc[S["rank"] <= 0, ["mid", "shard"]]
print(T.merge(ab, on=["mid", "shard"], how="inner").to_string())
print("\nrank_rows for those mids (any is_truth):")
m = Rr.merge(ab, on=["mid", "shard"], how="inner")
print(m.shape)
print(m[["mid", "shard", "key", "formula", "fused_rank", "final_rank", "is_truth", "lib_max"]].to_string())
