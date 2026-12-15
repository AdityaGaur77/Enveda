import pandas as pd

ROOT = r"C:\Users\adity\Downloads\Enveda"

# bench_hard.parquet: the 60-row pool window per molecule — check for SMILES
df = pd.read_parquet(ROOT + r"\work\hardbench\bench_hard.parquet", columns=["mid", "pid", "is_truth"])
print("bench_hard:", df.shape, "mols:", df.mid.nunique())
print(df.head(3).to_string())

# check all 76 columns for smiles/structure
full = pd.read_parquet(ROOT + r"\work\hardbench\bench_hard.parquet")
print("\nall columns:", full.columns.tolist())

# check a few rows for smiles-like data
for c in full.columns:
    sample = full[c].dropna().head(2)
    if sample.dtype == object or sample.dtype == "string":
        v = str(sample.iloc[0])[:100]
        if any(ch in v for ch in "CNOS") and len(v) > 10:
            print(f"  {c}: {v}")

# bench_hard_mols: truth smiles
mols = pd.read_parquet(ROOT + r"\work\hardbench\bench_hard_mols.parquet")
print("\nbench_hard_mols cols:", mols.columns.tolist())
print(mols[["mid", "key", "truth_smiles_train", "target_mass"]].head(3).to_string())
