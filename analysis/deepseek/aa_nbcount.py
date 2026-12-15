import pandas as pd
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
d = pd.read_parquet(W / "analog_neighbors.parquet")
print("pairs", len(d), "queries", d.key.nunique())
for tau in (0.85, 0.90):
    n = d[d.modcos >= tau].groupby("key").size().reindex(d.key.unique(), fill_value=0)
    print(f"keys >= {tau} per query:", {k: round(float(v), 3) for k, v in
          n.describe()[["min", "25%", "50%", "75%", "max"]].items()})
t1 = d[d.prank == 1].modcos
print("top-1 modcos: median %.3f p10 %.3f min %.3f" % (t1.median(), t1.quantile(.1), t1.min()))
print("queries with all 60 >= .85:", int((d[d.modcos >= .85].groupby("key").size() >= 60).sum()))
