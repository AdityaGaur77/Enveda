from pathlib import Path

import pandas as pd

path = Path(__file__).resolve().parents[2] / "analysis/deepseek/p524_kaggle_out/submission.csv"
frame = pd.read_csv(path, dtype=str, keep_default_na=False)
lengths = frame.smiles.str.split(";").str.len()
print("shape", frame.shape)
print("length counts", lengths.value_counts().sort_index().to_dict())
print(frame.loc[lengths > 1, ["molecule_id", "smiles"]].head(15).to_string(index=False))
