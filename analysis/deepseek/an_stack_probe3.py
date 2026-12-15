import pandas as pd
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
st = pd.concat([pd.read_csv(ROOT / f"work/out_v66-sim{k}/sim_truth.csv") for k in range(3)])
mids = set(st.mid.astype(str))
print("mids", len(mids), list(mids)[:3])

te = pd.read_parquet(ROOT / "data/test.parquet")
print("test", te.shape, list(te.columns), "mids", te.molecule_id.nunique())
print("intersection", len(mids & set(te.molecule_id.astype(str))))

tr = pd.read_parquet(ROOT / "data/train.parquet")
print("train", tr.shape, "mids", tr.molecule_id.nunique(), "intersection", len(mids & set(tr.molecule_id.astype(str))))

for k in range(3):
    p = ROOT / f"work/synth/test_sim/part_{k:05d}.parquet"
    if p.exists():
        df = pd.read_parquet(p)
        print(p.name, df.shape, list(df.columns)[:8], "intersection", len(mids & set(df.molecule_id.astype(str))))
