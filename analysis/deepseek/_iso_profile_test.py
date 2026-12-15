import pandas as pd
import numpy as np

p = r"C:\Users\adity\Downloads\Enveda\data\test.parquet"
t = pd.read_parquet(p)
print(t.shape)
print(t.head(3).to_string()[:3000])
print("\nmolecules", t.molecule_id.nunique())
g = t.groupby("molecule_id")
print("\nrows per molecule:", g.size().value_counts().to_dict())
print("\nspectrum_id sample:", t.spectrum_id.head(10).tolist())
print("\nper molecule: adduct sets")
print(g.adduct.apply(lambda s: tuple(sorted(set(s)))).value_counts().head(10))
print("\nper molecule: instrument sets")
print(g.instrument_type.apply(lambda s: tuple(sorted(set(s)))).value_counts().head(10))
print("\nper molecule: mode sets")
print(g.ionization_mode.apply(lambda s: tuple(sorted(set(s)))).value_counts().head(10))
ce = t.collision_energy_ev.apply(lambda x: tuple(np.round(x, 2)) if x is not None else ())
print("\nCE per row value_counts")
print(ce.value_counts().head(12))
print("\nCE orig")
print(t.collision_energy_orig.value_counts().head(12))
print("\nCE orig units", t.collision_energy_orig_units.value_counts().to_dict())
print("\nnum peaks stats", t.ms2_mzs.apply(len).describe())
print("\nprecursor_mz", t.precursor_mz.describe())
print("\nbase_peak_intensity", t.base_peak_intensity.describe())
# within molecule: CE spread
def cespread(s):
    v = sorted({round(float(x), 1) for xs in s for x in (xs if xs is not None else [])})
    return tuple(v)
print("\nper-molecule CE lists")
print(g.collision_energy_ev.apply(cespread).value_counts().head(10))
print("\nmolecule_id examples", t.molecule_id.unique()[:10].tolist())
