import pandas as pd
t = pd.read_parquet(r'C:\Users\adity\Downloads\Enveda\data\test.parquet')
print(t.shape)
print('molecules', t.molecule_id.nunique())
print(t.columns.tolist())
print(t[['molecule_id', 'precursor_mz', 'adduct']].head())
