import glob
from pathlib import Path
import pandas as pd

pm = Path(r"ext/ahmedberatozer__casmi26-v2-pool/pool_meta.parquet")
print("pool_meta exists", pm.exists())
if pm.exists():
    df = pd.read_parquet(pm, columns=None)
    print("shape", df.shape)
    print("cols", list(df.columns)[:40])
    for c in ("pid", "train_sid", "key", "mass"):
        print(" has", c, c in df.columns)

for pat in ("vt_mass.npy", "vt_pid.npy", "vt_lp_e1.npy", "vt_tfmask.npy", "train.parquet", "test.parquet"):
    hits = glob.glob(f"**/{pat}", recursive=True)[:5]
    print(f"{pat}: {len(hits)} local hits {hits}")
