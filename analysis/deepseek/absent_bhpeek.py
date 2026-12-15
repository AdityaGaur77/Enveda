import pathlib

import pandas as pd

R = pathlib.Path(r"C:\Users\adity\Downloads\Enveda")
b = pd.read_parquet(R / "work/hardbench/bench_hard.parquet")
print("bench_hard", b.shape)
print(list(b.columns))
print(b.head(2).to_string())
print("\nrows per mid:", b.groupby("mid").size().describe().round(1).to_dict())
M = pd.read_parquet(R / "work/hardbench/bench_hard_mols.parquet")
print("\nbench_hard_mols", M.shape, list(M.columns))
print(M[["mid", "stratum", "truth_win_rank", "n_window", "n_window_scored"]].describe().round(1).to_string()
      if "n_window_scored" in M else M[["mid", "stratum", "truth_win_rank", "n_window"]].describe().round(1).to_string())
