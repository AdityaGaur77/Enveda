from pathlib import Path
import pandas as pd

ROOT = Path(r"C:\Users\adity\Downloads\Enveda")
te = pd.read_parquet(ROOT / "data/test.parquet", columns=["molecule_id", "instrument_type", "adduct", "ionization_mode"])
print("test rows", len(te), "molecules", te.molecule_id.nunique())
print(te.groupby("molecule_id").size().describe().to_dict())
print(te.instrument_type.astype(str).str.lower().value_counts().to_dict())
