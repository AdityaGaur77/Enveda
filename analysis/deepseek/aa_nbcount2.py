import pandas as pd
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
d = pd.read_parquet(W / "analog_neighbors.parquet")
t1 = d[d.prank == 1].modcos
print("bench top-1: n", len(t1), "share>=.85", round(float((t1 >= .85).mean()), 3),
      "share>=.90", round(float((t1 >= .90).mean()), 3))
n = d.groupby("key").size()
print("pairs per query", n.describe()[["min", "50%", "max"]].to_dict())
