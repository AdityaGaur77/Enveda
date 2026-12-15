import pandas as pd
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "work/msgpt"
for k in range(6):
    st = pd.read_csv(ROOT / f"work/out_v66-sim{k}/sim_truth.csv")
    print("shard", k, "mids", len(st), "sample", st.mid.head(2).tolist())
for n in ["sim0_test", "sim1_test", "sim2_test"]:
    df = pd.read_parquet(W / f"{n}.parquet")
    ids = set(df.molecule_id.astype(str))
    print(n, len(ids), "overlap with shard mid sets:")
    for k in range(6):
        st = set(pd.read_csv(ROOT / f"work/out_v66-sim{k}/sim_truth.csv").mid.astype(str))
        print("   shard", k, len(ids & st), "/", len(st))
