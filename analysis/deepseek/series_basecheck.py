import json
import numpy as np
import pandas as pd
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
b = json.loads((W / "big_depth_bench.json").read_text())
df = pd.DataFrame(b["rows"])
print("n", len(df), "cols", list(df.columns))
for col in ("rank_pop", "rank_model", "rank_blend"):
    r = df[col].astype(float)
    print(col, "median", r.median(), "top1", int((r <= 1).sum()), "top5", int((r <= 5).sum()),
          "top25", int((r <= 25).sum()), "top60", int((r <= 60).sum()),
          "slots", round(float(np.where(r <= 5, 1 / (2 * r), 0).mean()), 5),
          "board", round(0.4 * 796 / 897 * float(np.where(r <= 5, 1 / (2 * r), 0).mean()), 5))
print("\nrows with rank_model>3000", int((df.rank_model > 3000).sum()))
