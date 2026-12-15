import pandas as pd, numpy as np
from pathlib import Path
R = Path(r"C:\Users\adity\Downloads\Enveda")
frames = []
for k in range(6):
    df = pd.read_parquet(R / f"work/out_v66-sim{k}/rank_rows.parquet")
    print(k, df.shape, "mids", df.mid.nunique(), "src", df.src.value_counts().to_dict())
    frames.append(df)
A = pd.concat(frames, ignore_index=True)
print("ALL", A.shape, A.mid.nunique())
print("src", A.src.value_counts().to_dict())
print("is_truth by src", A.groupby("src").is_truth.sum().to_dict())
print("pc_rank nonnull", A.pc_rank.notna().sum(), "min", A.pc_rank.min(), "max", A.pc_rank.max())
t = A[A.is_truth == 1]
print("truth rows", len(t), "pc_rank nonnull", t.pc_rank.notna().sum())
print(t[["mid","key","src","pc_rank","final_rank","fused_rank","v_rank","e_rank"]].head(20).to_string())
print("final_rank dist of truth", t.final_rank.value_counts().sort_index().head(30).to_dict())
print("pc_rank dist truth", t.pc_rank.dropna().value_counts().sort_index().head(30).to_dict())
