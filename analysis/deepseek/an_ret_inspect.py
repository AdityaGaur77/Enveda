import pandas as pd
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
for name in ("an_cold_enveda_neighbors.parquet", "analog_deployed_neighbors.parquet"):
    d = pd.read_parquet(W / name)
    print(name, d.shape)
    print(" cols:", list(d.columns))
    print(d.head(3).to_string())
    print(" keys:", d.key.nunique(), "prank range", int(d.prank.min()), int(d.prank.max()))
    print()
s = pd.read_parquet(W / "an_ret_smoke.parquet")
print("smoke", s.shape, list(s.columns))
print(s.head(8).to_string())
