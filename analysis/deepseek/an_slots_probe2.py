import pandas as pd
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
df = pd.read_parquet(ROOT / "work/out_v66-sim0/rank_rows.parquet")
print(df.shape)
print("mids", df.mid.nunique())
g = df.groupby("mid").size()
print(g.describe())
print(g.value_counts().head(10))
print("truths", df.is_truth.sum())
print(df[df.is_truth][["mid", "final_rank", "fused_rank"]].head(10).to_string())
print("final_rank max", df.final_rank.max(), "nan", df.final_rank.isna().sum())
print(df.src.value_counts())
print(df.cls1.value_counts(dropna=False))
print(df.groupby("mid").is_truth.sum().value_counts())
