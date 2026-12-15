from pathlib import Path

import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda\work")
for k in range(6):
    d = ROOT / f"out_v66-sim{k}"
    print("==", d.name)
    for p in sorted(d.iterdir())[:20]:
        print("   ", p.name, p.stat().st_size)
d = pd.read_parquet(ROOT / "out_v66-sim0" / "rank_rows.parquet")
print(d.shape)
print(d.dtypes)
print(d.head(3).to_string()[:1500])
