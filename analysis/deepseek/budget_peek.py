from pathlib import Path

import pandas as pd

for d in ("v62-sim0_v1", "v65-sim0", "v66-sim0"):
    p = Path("work") / f"out_{d}"
    print("=====", p)
    for f in ("sim_ranks.csv", "sim_truth.csv"):
        fp = p / f
        if not fp.exists():
            print(f, "MISSING")
            continue
        df = pd.read_csv(fp)
        print(f, df.shape, list(df.columns))
        print(df.head(3).to_string()[:800])
    for f in ("rank_rows.parquet", "eng1_rows.parquet"):
        fp = p / f
        if not fp.exists():
            continue
        df = pd.read_parquet(fp)
        print(f, df.shape, list(df.columns))
        print(df.head(2).to_string()[:600])
