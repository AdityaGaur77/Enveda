import pandas as pd
from pathlib import Path
R = Path(r"C:\Users\adity\Downloads\Enveda")
rows = []
for k in (0, 1, 2):
    t = pd.read_parquet(R / f"work/msgpt/sim{k}_test.parquet",
                        columns=["molecule_id", "ionization_mode", "adduct", "instrument_type"])
    t["molecule_id"] = t.molecule_id.astype(str)
    t["mode"] = t.ionization_mode.astype(str).str.lower()
    rows.append(t)
t = pd.concat(rows, ignore_index=True)
print(t.shape, "mols", t.molecule_id.nunique())
print("raw ionization_mode values:", t.ionization_mode.astype(str).value_counts().to_dict())
print("lower:", t["mode"].value_counts().to_dict())
comp = t.groupby("molecule_id")["mode"].agg(lambda s: "+".join(sorted(set(s))))
print("\nmolecule-level mode composition:")
print(comp.value_counts().to_string())
print("\nadduct values:", t.adduct.astype(str).value_counts().to_dict())
print("instrument:", t.instrument_type.astype(str).value_counts().to_dict())
