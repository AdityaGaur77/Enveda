import pathlib

import pandas as pd

R = pathlib.Path(r"C:\Users\adity\Downloads\Enveda")
b = pd.read_parquet(R / "work/hardbench/baseline_ranks.parquet")
print(b.columns.tolist())
print(b.shape)
print(b.head(3).to_string())
cut = b[~b.truth_in_cap]
print("\ncut n", len(cut))
print("cut frag_def describe:\n", cut.frag_def.describe().to_string())
print("\ncut truth_win_rank describe:\n", cut.truth_win_rank.describe().to_string())
print("\ncut rows frag_def<=25:", int((cut.frag_def <= 25).sum()),
      "| frag_def nan:", int(cut.frag_def.isna().sum()), "| eng nan:", int(cut.eng.isna().sum()))
print("\nany frag_def == eng equal?", int((cut.frag_def == cut.eng).sum()))
