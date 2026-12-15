import pandas as pd, numpy as np

t = pd.read_parquet("data/test.parquet")
print("test.parquet shape:", t.shape, "unique molecule_id:", t.molecule_id.nunique())
print("adducts:\n", t.adduct.value_counts())
print("ionization_mode:\n", t.ionization_mode.value_counts())
print("instrument_type:\n", t.instrument_type.value_counts())
print("spectra per mol:\n", t.groupby("molecule_id").size().value_counts().sort_index())
print("adducts per mol:\n", t.groupby("molecule_id").adduct.nunique().value_counts().sort_index())
print("CE values:", t.collision_energy_ev.apply(lambda x: tuple(x) if x is not None else ()).value_counts().head(10))

# Check if different molecule_ids have suspiciously close precursor_mz or common in-source shifts (H2O, CO2, hexose 162, etc.)
# Wait: visible test.parquet is train-derived, let's check what train.parquet looks like for timsTOF plant/NP spectra
tr_meta = pd.read_parquet("data/train.parquet", columns=["ingest_lib", "inchikey14", "ionization_mode", "instrument_type", "adduct", "precursor_mz", "num_peaks", "collision_energy_orig"])
print("\ntrain.parquet shape:", tr_meta.shape)
print("ingest_lib:\n", tr_meta.ingest_lib.value_counts())
print("instrument_type:\n", tr_meta.instrument_type.value_counts().head(15))
tims = tr_meta[tr_meta.instrument_type.astype(str).str.contains("tims", case=False, na=False)]
print("timsTOF rows:", len(tims), "unique ik14:", tims.inchikey14.nunique())
print("timsTOF ingest_lib:\n", tims.ingest_lib.value_counts())
print("timsTOF adducts:\n", tims.adduct.value_counts().head(15))
