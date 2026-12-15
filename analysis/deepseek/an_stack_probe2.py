import pandas as pd
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
for p in ["work/msgpt/sim0_test.parquet", "work/msgpt/sim1_test.parquet"]:
    df = pd.read_parquet(ROOT / p)
    print("==", p, df.shape, list(df.columns))
    print(df.head(2).to_string()[:1200])
    print()

st = pd.concat([pd.read_csv(ROOT / f"work/out_v66-sim{k}/sim_truth.csv").assign(shard=k) for k in range(3)])
print("sim_truth", st.shape, "unique mids", st.mid.nunique(), "shards", st.shard.value_counts().to_dict())
print(st.head(3).to_string())
