import glob
import os

import pandas as pd

ROOT = r"C:\Users\adity\Downloads\Enveda"

# hardbench files
for pat in ["work/hardbench/*"]:
    hits = glob.glob(os.path.join(ROOT, pat))
    for h in sorted(hits):
        sz = os.path.getsize(h)
        print(f"{sz:>12} {h}")

# baseline_ranks columns
p = os.path.join(ROOT, "work/hardbench/baseline_ranks.parquet")
if os.path.isfile(p):
    df = pd.read_parquet(p)
    print("\nbaseline_ranks:", df.shape)
    print("columns:", df.columns.tolist())
    print(df.head(3).to_string())
    print("\nmols:", df.groupby("mid" if "mid" in df.columns else df.columns[0]).ngroups)

# also check other hardbench parquets
for f in glob.glob(os.path.join(ROOT, "work/hardbench/*.parquet")):
    if "baseline" not in f:
        d = pd.read_parquet(f)
        print(f"\n{os.path.basename(f)}: {d.shape}, cols: {d.columns.tolist()[:15]}")
