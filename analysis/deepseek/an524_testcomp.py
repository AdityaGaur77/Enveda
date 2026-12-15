import pandas as pd, sys
from pathlib import Path
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = Path(r"C:/Users/adity/Downloads/Enveda")
t = pd.read_parquet(ROOT/"data/test.parquet")
print("test.parquet", t.shape)
print("cols", list(t.columns))
print("unique molecule_id", t.molecule_id.nunique())
if "ionization_mode" in t:
    print(t.ionization_mode.astype(str).value_counts(dropna=False).to_string())
    pos = t.assign(p=t.ionization_mode.astype(str).str.lower().str.startswith("pos")).groupby("molecule_id").p.all()
    print("molecules all-positive:", int(pos.sum()), "/", len(pos))
if "adduct" in t:
    print("\nadduct top:")
    print(t.adduct.astype(str).value_counts().head(12).to_string())
print("\ntrain.parquet")
tr = pd.read_parquet(ROOT/"data/train.parquet")
print(tr.shape, "unique ids", tr.molecule_id.nunique() if "molecule_id" in tr else "n/a")
