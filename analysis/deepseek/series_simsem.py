import pandas as pd
import numpy as np
from pathlib import Path

R = Path(r"C:\Users\adity\Downloads\Enveda")
df = pd.read_parquet(R / "analysis/deepseek/work/budget/sim_rank_rows.parquet")
print("rows per mid:", df.groupby("mid").size().describe().to_dict())
print("pc_rank value counts head:", df.pc_rank.value_counts().sort_index().head(12).to_dict())
print("share pc_rank==99:", float((df.pc_rank == 99).mean()))
print("unique pc_rank per mid (mean):", df.groupby("mid").pc_rank.nunique().mean())
print("rows with pc_rank<99 per mid:", df[df.pc_rank < 99].groupby("mid").size().describe().to_dict())
print("mids with any pc_rank<99:", df[df.pc_rank < 99].mid.nunique())

t = df[df.is_truth == 1]
print("\ntruth rows", len(t), "pc<99", int((t.pc_rank < 99).sum()), "pc==99", int((t.pc_rank == 99).sum()))
print(t.groupby("src").agg(n=("mid", "size"), pc_lt99=("pc_rank", lambda s: int((s < 99).sum())),
                           med=("pc_rank", "median")).to_string())
print("\nexample mid with deep truth")
mids = t[(t.pc_rank < 99)].mid.unique()[:3]
for m in mids:
    sub = df[df.mid == m].sort_values("pc_rank")
    print("==", m, sub.shape)
    print(sub[["smiles", "key", "src", "pc_rank", "final_rank", "is_truth"]].head(8).to_string())
