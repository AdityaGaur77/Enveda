import pandas as pd
from pathlib import Path

R = Path(r"C:\Users\adity\Downloads\Enveda")
df = pd.read_parquet(R / "analysis/deepseek/work/budget/sim_rank_rows.parquet")
m = df.mid.iloc[0]
sub = df[df.mid == m].sort_values(["final_rank", "fused_rank"])
print("mid", m, "rows", len(sub))
print(sub[["smiles", "key", "src", "fused_rank", "fused_score", "final_rank", "is_truth", "cls1"]].to_string()[:2000])
print("\nper mid: rows", df.groupby("mid").size().describe().to_dict())
print("final_rank max/min per mid:",
      df.groupby("mid").final_rank.agg(["min", "max", "nunique"]).describe().to_string())
print("\ncls1 counts", df.cls1.value_counts().to_dict())
print("rows per (mid, cls1)", df.groupby(["mid", "cls1"]).size().describe().to_dict())
