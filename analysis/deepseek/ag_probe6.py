import pandas as pd
from pathlib import Path
R = Path(r"C:\Users\adity\Downloads\Enveda")
for k in (0, 1, 2):
    t = pd.read_parquet(R / f"work/msgpt/sim{k}_test.parquet")
    st = pd.read_csv(R / f"work/out_v69-fair{k}/sim_truth.csv")
    mids = set(t.molecule_id.astype(str))
    tr = set(st.mid.astype(str))
    print(f"shard {k}: test rows {len(t)} mols {len(mids)} | truth {len(tr)} | truth-in-test {len(tr & mids)}")
    print("  test ids sample:", list(mids)[:4], " truth ids sample:", list(tr)[:4], " overlap:", list(tr & mids)[:3])
