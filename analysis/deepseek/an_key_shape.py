from pathlib import Path
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
for k in range(3):
    p = ROOT / f"work/out_v69-fair{k}/rank_rows.parquet"
    if p.exists():
        d = pd.read_parquet(p)
        print(p.relative_to(ROOT), d.shape, "mids", d.mid.nunique(), flush=True)
        print(d.columns.tolist(), flush=True)
        print(d.head(2).to_string(), flush=True)
    else:
        print("missing", p, flush=True)
