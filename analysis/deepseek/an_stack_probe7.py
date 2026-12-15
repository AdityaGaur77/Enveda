import pandas as pd
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
for k in (0,):
    p = ROOT / f"work/out_v66-sim{k}/eng1_rows.parquet"
    df = pd.read_parquet(p)
    print("== eng1", df.shape, "mid unique", df.mid.nunique())
    print(list(df.columns))
    print(df.head(2).T.to_string()[:3000])

r = pd.read_parquet(ROOT / "work/out_v66-sim0/rank_rows.parquet")
print("\n== rank_rows", r.shape, list(r.columns))
print(r.head(2).T.to_string()[:1200])
