import json
from pathlib import Path
import pandas as pd

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
j = json.loads((W / "an_slots_score_warm.json").read_text())
df = pd.DataFrame(j["rows"])
print(df.shape, df.status.value_counts().to_dict())
ok = df[df.status == "ok"]
print("len ok", len(ok))
for c in ["r_base", "r_shipped5", "r_rank1_12468", "base_rank", "truth_rank"]:
    v = pd.to_numeric(ok[c], errors="coerce")
    print(c, "dtype", v.dtype, "min", v.min(), "n==1", int((v == 1).sum()),
          "n==0", int((v == 0).sum()), "mean", float(v.mean()), "nuniq", v.nunique())
print((pd.to_numeric(ok.r_base) == 1).mean())
print(pd.crosstab(pd.to_numeric(ok.r_base), pd.to_numeric(ok.base_rank)).to_string())
