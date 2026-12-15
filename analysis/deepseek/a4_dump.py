import pandas as pd, numpy as np, pyarrow.parquet as pq

ROOT = r"C:\Users\adity\Downloads\Enveda\data"
sch = pq.read_schema(ROOT + r"\test.parquet")
print("SCHEMA:")
for f in sch:
    print("  ", f.name, f.type)
df = pd.read_parquet(ROOT + r"\test.parquet")
print("\nshape", df.shape)
print("\ncolumns:", df.columns.tolist())
print("\nhead:")
with pd.option_context('display.max_columns', None, 'display.width', 250):
    print(df.head(3).to_string())
print("\nnulls:", df.isna().sum().to_dict())
for c in df.columns:
    n = df[c].nunique(dropna=False)
    print(f"nunique[{c}] = {n}")
    if n <= 40 and c not in ("ms2_mzs", "ms2_intensities"):
        vc = df[c].value_counts(dropna=False)
        print(vc.to_string())
# per molecule
g = df.groupby("molecule_id")
print("\nspectra per molecule:", g.size().describe().to_string())
print("adduct combos per molecule (max):", g["adduct"].nunique().max() if "adduct" in df else None)
print("\nfirst 15 rows ordering (id, adduct, ce if present):")
cols = [c for c in df.columns if c not in ("ms2_mzs", "ms2_intensities")]
print(df[cols].head(15).to_string())
