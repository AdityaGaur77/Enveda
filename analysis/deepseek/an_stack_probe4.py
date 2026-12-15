import pandas as pd
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
for p in ["work/out_v66-sim0/eng1_rows.parquet", "work/out_v66-sim0/sim_ranks.csv",
          "work/hardbench/bench_hard_spectra.parquet", "work/frigid/spectra.parquet"]:
    p = ROOT / p
    df = pd.read_parquet(p) if p.suffix == ".parquet" else pd.read_csv(p, nrows=5)
    print("==", p.relative_to(ROOT), df.shape, list(df.columns))
    print(df.head(2).to_string()[:900])
    print()
