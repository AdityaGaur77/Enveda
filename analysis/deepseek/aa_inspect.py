import pandas as pd
from pathlib import Path

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
W = ROOT / "analysis/deepseek/work"

for name in ["big_depth_population.parquet", "big_depth_tims_spectra.parquet", "big_depth_windows.parquet",
             "analog_neighbors.parquet", "analog_testq.parquet"]:
    p = W / name
    df = pd.read_parquet(p)
    print("=" * 70)
    print(name, df.shape)
    print(list(df.columns))
    print(df.head(2).to_string()[:1200])
    print()

print("=" * 70)
tr = pd.read_parquet(ROOT / "data/train.parquet")
print("train", tr.shape, list(tr.columns))
print(tr.head(1).to_string()[:800])
for c in ["source", "ingest_lib", "instrument_type", "adduct", "ionization_mode"]:
    if c in tr.columns:
        print("---", c, tr[c].nunique())
        print(tr[c].value_counts(dropna=False).head(15).to_string())

print("=" * 70)
te = pd.read_parquet(ROOT / "data/test.parquet")
print("test", te.shape, list(te.columns))
print(te.head(1).to_string()[:800])
for c in ["source", "ingest_lib", "instrument_type", "adduct", "ionization_mode"]:
    if c in te.columns:
        print("---", c, te[c].nunique())
        print(te[c].value_counts(dropna=False).head(15).to_string())
