import pandas as pd
from pathlib import Path
W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
for p in ["an_slots_nb_warm.parquet", "analog_var_neighbors_2ad.parquet",
          "an_self/pairs.parquet", "an_self/stage1_meta.parquet",
          "an_cold_enveda_neighbors.parquet"]:
    d = pd.read_parquet(W / p)
    print("==", p, d.shape)
    print(d.head(3).to_string())
    print(d.dtypes.to_dict())
