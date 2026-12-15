import pathlib

import pandas as pd

R = pathlib.Path(r"C:\Users\adity\Downloads\Enveda")
tr = pd.read_parquet(R / "data/train.parquet", columns=["inchikey14", "adduct", "precursor_mz", "ionization_mode"])
print(tr.adduct.value_counts().head(25).to_string())
print("\nionization x adduct (top):")
print(tr.groupby(["ionization_mode", "adduct"]).size().sort_values(ascending=False).head(20).to_string())

vt = pd.read_parquet(R / "work/validation_intel/visible_test_truth.parquet")
print("\nvisible_test_truth", vt.shape, list(vt.columns))
print(vt.head(2).to_string())
