import pandas as pd
from pathlib import Path
ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
for d in sorted((ROOT/"work").glob("out_v66-sim*")):
    print("===", d.name)
    for f in ("sim_truth.csv", "sim_ranks.csv"):
        p = d / f
        if p.exists():
            df = pd.read_csv(p)
            print(f, df.shape, list(df.columns))
            print(df.head(4).to_string()[:900])
    print()
