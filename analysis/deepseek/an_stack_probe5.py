import pandas as pd
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
st = pd.concat([pd.read_csv(ROOT / f"work/out_v66-sim{k}/sim_truth.csv") for k in range(3)])
mids = set(st.mid.astype(str))

for p in ["work/hardbench/bench_hard_spectra.parquet", "work/frigid/spectra.parquet",
          "work/msgpt/sim0_test.parquet", "work/msgpt/sim1_test.parquet", "work/msgpt/sim2_test.parquet"]:
    df = pd.read_parquet(ROOT / p, columns=["mid"] if "hardbench" in p or "frigid" in p else ["molecule_id"])
    col = "mid" if "mid" in df.columns else "molecule_id"
    s = set(df[col].astype(str))
    print(p, len(s), "intersect", len(mids & s), "sample", list(s)[:2])
