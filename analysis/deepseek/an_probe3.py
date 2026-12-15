from pathlib import Path

import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
print("== data")
for p in sorted((ROOT / "data").iterdir()):
    print("  ", p.name, p.stat().st_size)
for name in ("train.parquet", "test.parquet"):
    p = ROOT / "data" / name
    if p.exists():
        d = pd.read_parquet(p)
        print(name, d.shape, list(d.columns))
        print(d.head(2).to_string()[:600])
        print("molecule ids", d.molecule_id.nunique())
# mids in sim test files
mids = {}
for k in range(3):
    d = pd.read_parquet(ROOT / f"work/msgpt/sim{k}_test.parquet")
    mids[k] = set(d.molecule_id.astype(str))
    print("sim", k, "rows", len(d), "mids", len(mids[k]), "cols", list(d.columns))
print("overlap 0/1", len(mids[0] & mids[1]), "0/2", len(mids[0] & mids[2]))
frames = []
for k in range(6):
    d = pd.read_parquet(ROOT / f"work/out_v66-sim{k}/rank_rows.parquet")
    d["shard"] = k
    frames.append(d)
df = pd.concat(frames, ignore_index=True)
rmids = set(df.mid.astype(str))
for k in range(3):
    print("sim", k, "test mids in rank_rows:", len(mids[k] & rmids), "of", len(mids[k]))
print("rank_rows mids per shard:", df.groupby("shard").mid.nunique().to_dict())
allsp = mids[0] | mids[1] | mids[2]
print("with-spectra mids total", len(allsp), "in rank_rows", len(allsp & rmids))
