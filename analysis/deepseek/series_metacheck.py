import pandas as pd
from pathlib import Path

W = Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
m = pd.read_parquet(W / "series_t1_meta.parquet")
print(m.columns.tolist())
print(m[["n_rows", "n_keys", "truth_rank"]].describe().to_string())
print("median n_keys", m.n_keys.median(), "median truth_rank", m.truth_rank.median())
print("truth_rank > 5:", int((m.truth_rank > 5).sum()), " >25:", int((m.truth_rank > 25).sum()))
print("windows", len(m))
