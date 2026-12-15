import pandas as pd
d = pd.read_parquet('work/isobench/features.parquet')
print(d.shape)
print(d.columns.tolist())
print(d.head(3).to_string()[:2500])
print('mids', d.mid.nunique())
print(d.groupby('mid').size().describe())
print('truth', d.truth.sum())
