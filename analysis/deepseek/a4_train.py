import pandas as pd, pyarrow.parquet as pq, numpy as np, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")
ROOT = r"C:\Users\adity\Downloads\Enveda\data"
f = pq.ParquetFile(ROOT + r"\train.parquet")
print("train rows:", f.metadata.num_rows, "row groups:", f.num_row_groups)
cols = ["ingest_lib", "adduct", "ionization_mode", "instrument_type", "collision_energy_orig",
        "collision_energy_ev", "collision_energy_orig_units", "base_peak_intensity", "num_peaks"]
t = f.read_row_group(0, columns=cols).to_pandas()
print("\nrow group 0:", len(t))
print("\ningest_lib:", t.ingest_lib.value_counts().to_string())
print("\ninstrument_type:", t.instrument_type.value_counts().to_string())
print("\nadduct:", t.adduct.value_counts().head(12).to_string())
multi = t.collision_energy_orig.astype(str).str.contains(",")
print("\nmulti-CE (merged) rows in rg0:", int(multi.sum()), "/", len(t))
print("units:", t.collision_energy_orig_units.value_counts().to_dict())
print("\ncollision_energy_ev head:", [list(x)[:4] if hasattr(x, "__len__") else x for x in t.collision_energy_ev.head(5)])
print("\nper ingest_lib multi-CE rate:")
print(pd.crosstab(t.ingest_lib, multi).to_string())
