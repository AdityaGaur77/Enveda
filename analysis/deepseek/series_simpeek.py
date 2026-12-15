import pandas as pd, json
from pathlib import Path
R = Path(r"C:\Users\adity\Downloads\Enveda")
d = R / "work/out_v66-sim0"
for f in ("rank_rows.parquet", "eng1_rows.parquet"):
    p = d / f
    df = pd.read_parquet(p)
    print("==", f, df.shape)
    print(list(df.columns))
    print(df.head(3).to_string()[:1500])
    print()
for f in ("sim_truth.csv", "sim_ranks.csv"):
    p = d / f
    df = pd.read_csv(p)
    print("==", f, df.shape, list(df.columns))
    print(df.head(4).to_string()[:1200])
    print()
