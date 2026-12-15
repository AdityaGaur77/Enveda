import json
import numpy as np
import pandas as pd
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
for name in ("an_full_warm.json", "an_full_cold.json"):
    d = json.loads((W / name).read_text(encoding="utf-8"))
    df = pd.DataFrame(d["rows"])
    print("==", name)
    for arm in ("rank_model", "shipped_cos4", "ins_full1", "ins_1_pool25"):
        r = df[arm].astype(float)
        print(f"  {arm:14s} rank==2 {int((r == 2).sum()):3d}  rank==1 {int((r == 1).sum()):3d}"
              f"  in2-5 {int(r.between(2, 5).sum()):3d}  in25 {int(r.between(1, 25).sum()):3d}")
    m = df["rank_model"].astype(float)
    ins2 = df["ins_full1"].astype(float) == 2
    print("  rows with ins_full1==2:", int(ins2.sum()),
          "of which rank_model NaN:", int((ins2 & m.isna()).sum()))
    print("  rows with ins_full1==4/6/8/10:",
          {int(v): int((df.ins_full1.astype(float) == v).sum()) for v in (4, 6, 8, 10)})
