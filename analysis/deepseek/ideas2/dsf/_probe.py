import pandas as pd

df = pd.read_parquet('work/out_v69-fair0/rank_rows.parquet')
print(df.shape)
print(df.columns.tolist())
print(df.head(3).to_string())
print('--- dtypes')
print(df.dtypes)
print('--- n mid')
print(df['mid'].nunique() if 'mid' in df else 'no mid')
