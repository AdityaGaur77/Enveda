import pandas as pd
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
for n in ["analog_deployed_neighbors.parquet", "an_cold_enveda_neighbors.parquet",
          "an_cold2_neighbors.parquet", "analog_neighbors.parquet"]:
    df = pd.read_parquet(W / n)
    print(n, df.shape, df.columns.tolist())
    print(df.head(2).to_string())
    print()
