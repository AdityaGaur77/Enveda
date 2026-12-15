import sys
from pathlib import Path
import pandas as pd

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
names = sys.argv[1:] or ["an_ret_candidates_warm.parquet", "an_ret_candidates_cold.parquet"]
for f in names:
    d = pd.read_parquet(W / f)
    print("\n", f, d.shape)
    print("queries", d.key.nunique(), "strict rows", int(d.strict.sum()),
          "strict queries", d[d.strict].key.nunique() if d.strict.any() else 0)
    st = d[d.strict].groupby("key").size()
    print("strict per query", st.describe().round(2).to_dict() if len(st) else {})
    print("wide per query", d.groupby("key").size().describe().round(2).to_dict())
    print("cos quantiles", d.modcos.quantile([.1, .5, .9]).round(3).tolist(),
          ">=0.6:", f"{100 * d.strict.mean():.1f}%")
    print(d[["modcos", "ent", "nl", "jac"]].corr().round(2).to_string())
