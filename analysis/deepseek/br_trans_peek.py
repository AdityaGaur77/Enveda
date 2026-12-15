import pandas as pd
t = pd.read_parquet('data/test.parquet')
print(t.shape)
print(t.columns.tolist())
print('mols', t.molecule_id.nunique())
print(t.head(3).to_string()[:3000])
print('--- per molecule counts')
print(t.groupby('molecule_id').size().describe())
