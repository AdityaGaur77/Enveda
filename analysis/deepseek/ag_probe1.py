import pandas as pd, json
from pathlib import Path
R = Path(r"C:\Users\adity\Downloads\Enveda")
for tag in ["v69-fair0", "v66-sim0"]:
    d = R / "work" / f"out_{tag}"
    print("=" * 30, d)
    print([p.name for p in d.iterdir()][:60])
    for f in ["sim_truth.csv", "sim_ranks.csv"]:
        p = d / f
        if p.exists():
            df = pd.read_csv(p)
            print("--", f, df.shape)
            print(df.head(3).to_string())
            print(df.dtypes.to_dict())
    p = d / "rank_rows.parquet"
    if p.exists():
        df = pd.read_parquet(p)
        print("-- rank_rows", df.shape, list(df.columns))
        print(df.head(8).to_string())
