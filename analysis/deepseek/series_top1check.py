import json
from pathlib import Path

import pandas as pd

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
rows = []
for p in sorted((W / "series_t1").glob("w_*.parquet")):
    d = pd.read_parquet(p).sort_values(["score", "ckey"], ascending=[False, True])
    rows.append(dict(mid=p.stem[2:], top1_smi=d.smiles.iloc[0][:40],
                     top1_m=d.scaffold_m.iloc[0], top1_g=d.scaffold_g.iloc[0],
                     n_empty_m=int((d.scaffold_m == "").sum()), n_empty_g=int((d.scaffold_g == "").sum()),
                     n=len(d)))
t = pd.DataFrame(rows)
print("windows", len(t), "rows with empty top1 murcko", int((t.top1_m == "").sum()),
      "generic", int((t.top1_g == "").sum()))
print(t[["mid", "top1_m", "top1_g", "n_empty_m"]].to_string(index=False)[:2500])
