import pandas as pd, numpy as np

ROOT = r"C:\Users\adity\Downloads\Enveda\data"
df = pd.read_parquet(ROOT + r"\test.parquet")

for c in ["adduct", "ionization_mode", "instrument_type", "collision_energy_orig", "collision_energy_orig_units"]:
    print(f"\n== {c} ==")
    print(df[c].value_counts(dropna=False).to_string())

print("\n== collision_energy_ev list lengths ==")
ce_len = df.collision_energy_ev.apply(len)
print(ce_len.value_counts().to_string())

print("\n== spectra per molecule ==")
g = df.groupby("molecule_id")
sizes = g.size()
print(sizes.value_counts().sort_index().to_string())

print("\n== per-molecule spectrum 'shape': first-row CE-orig vs pattern ==")
def mol_pattern(sub):
    return tuple(sorted(sub.collision_energy_orig.astype(str)))
pat = g.apply(mol_pattern)
print(pat.value_counts().head(20).to_string())

print("\n== adduct x mode x instrument cross ==")
print(df.groupby(["adduct", "ionization_mode", "instrument_type"]).size().to_string())

print("\n== does every molecule have exactly one merged (multi-CE) spectrum? ==")
df["n_ce"] = ce_len
merged = df[df.n_ce > 1]
print("rows with multi-CE:", len(merged), "molecules covered:", merged.molecule_id.nunique(), "/", df.molecule_id.nunique())
print("per-molecule count of merged rows:", merged.groupby('molecule_id').size().value_counts().to_string())

print("\n== merged row position within molecule block ==")
pos = df.reset_index().groupby("molecule_id").cumcount()
df["pos"] = pos
print(df[df.n_ce > 1].pos.value_counts().to_string())

print("\n== precursor_mz range ==")
print(df.precursor_mz.describe().to_string())
print("\n== base_peak_intensity ==")
print(df.base_peak_intensity.describe().to_string())
