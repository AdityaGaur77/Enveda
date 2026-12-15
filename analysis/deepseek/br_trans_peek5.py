import pandas as pd
t = pd.read_parquet('data/test.parquet', columns=['molecule_id','spectrum_id','adduct','precursor_mz','ionization_mode','instrument_type'])
print(t.head(20).to_string())
print(t.spectrum_id.str.slice(0,20).head(20).tolist())
print('unique spec', t.spectrum_id.nunique(), 'rows', len(t))
print('instruments', t.instrument_type.value_counts().to_dict())
print('modes', t.ionization_mode.value_counts().to_dict())
print('adducts', t.adduct.value_counts().head(10).to_dict())
