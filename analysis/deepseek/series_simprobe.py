import pandas as pd
from pathlib import Path

R = Path(r"C:\Users\adity\Downloads\Enveda")
for k in range(3):
    p = R / f"work/msgpt/sim{k}_test.parquet"
    df = pd.read_parquet(p)
    print("==", p.name, df.shape)
    print(list(df.columns))
    print(df.head(2).to_string()[:600])
    print("mids", df.molecule_id.nunique(), "adducts", df.adduct.value_counts().to_dict())
    print()

for k in range(6):
    t = pd.read_csv(R / f"work/out_v66-sim{k}/sim_truth.csv")
    src = t.src.value_counts().to_dict()
    print("sim", k, len(t), src, "cls1", int(t.cls1.sum()) if "cls1" in t else None)
