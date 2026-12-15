import pathlib

import pandas as pd

R = pathlib.Path(r"C:\Users\adity\Downloads\Enveda")
B = R / "work/hardbench/baseline_ranks.parquet"
b = pd.read_parquet(B)
print("shape", b.shape)
print("cols", list(b.columns))
print(b.head(2).to_string())
print("\nstratum", b.stratum.value_counts(dropna=False).to_dict())
print("truth_in_cap", b.truth_in_cap.value_counts(dropna=False).to_dict())
print("\nn_same_formula quantiles", [int(b.n_same_formula.quantile(q)) for q in (0.1, 0.25, 0.5, 0.75, 0.9, 0.99)])
print("n rows", len(b), "nan n_same_formula", int(b.n_same_formula.isna().sum()))
for c in b.columns:
    if b[c].dtype.kind in "if" and c != "n_same_formula":
        print(f"  {c:16s} min {b[c].min():.2f} med {b[c].median():.2f} max {b[c].max():.2f} nan {b[c].isna().sum()}")
