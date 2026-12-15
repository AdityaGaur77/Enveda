import pandas as pd
from pathlib import Path

R = Path(r"C:\Users\adity\Downloads\Enveda")
D = R / "analysis/deepseek/work/budget"
Rr = pd.read_parquet(D / "sim_rank_rows.parquet")
S = pd.read_parquet(D / "sim_ranks.parquet")
T = pd.read_parquet(D / "sim_truth.parquet")

print("rank_rows", Rr.shape, list(Rr.columns))
print(Rr.head(3).to_string())
print("\ndtypes:\n", Rr.dtypes.to_string())

print("\nper-molecule row counts:", Rr.groupby(["mid", "shard"]).size().describe().to_string())
print("rank ranges:")
for c in ("fused_rank", "final_rank", "v_rank", "e_rank", "pc_rank", "sub_rank"):
    if c in Rr.columns:
        print(f"  {c}: min {Rr[c].min()} max {Rr[c].max()} nan {Rr[c].isna().sum()}")

print("\ntruth rows:", int((Rr.is_truth == 1).sum()), "of", len(Rr))
tt = Rr[Rr.is_truth == 1]
print("truth fused_rank dist (top 40):")
print(tt.fused_rank.value_counts().sort_index().head(40).to_string())
print("\ntruth with fused_rank>25:", int((tt.fused_rank > 25).sum()))
print("truth with final_rank>25:", int((tt.final_rank > 25).sum()))
print("truth fused rank > final rank (rerank promoted):", int((tt.fused_rank > tt.final_rank).sum()))

print("\nS cols", list(S.columns))
print(S.head(3).to_string())
print("S rank counts:\n", S["rank"].value_counts().sort_index().to_string())
print("\nT cols", list(T.columns))
print(T.head(2).to_string())
