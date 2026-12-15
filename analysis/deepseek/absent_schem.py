import pathlib

import pandas as pd

W = pathlib.Path(r"C:\Users\adity\Downloads\Enveda\analysis\deepseek\work")
Rr = pd.read_parquet(W / "budget/sim_rank_rows.parquet")
print(Rr.columns.tolist())
print(Rr.shape)
print(Rr.head(2).to_string())
S = pd.read_parquet(W / "budget/sim_ranks.parquet")
print("\nsim_ranks:", S.columns.tolist(), S.shape)
T = pd.read_parquet(W / "budget/sim_truth.parquet")
print("sim_truth:", T.columns.tolist(), T.shape)
