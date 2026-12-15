"""Probe rank_rows.parquet columns for per-family scores (an_xmodel step 0)."""
import pandas as pd

df = pd.read_parquet(r"C:\Users\adity\Downloads\Enveda\work\out_v66-sim0\rank_rows.parquet")
print("shape", df.shape)
print("columns:", list(df.columns))
print(df.head(3).T.to_string())
for c in df.columns:
    nn = df[c].notna().mean() if len(df) else 0
    print(f"{c}: dtype={df[c].dtype} nonnull={nn:.3f} nuniq={df[c].nunique()}")
