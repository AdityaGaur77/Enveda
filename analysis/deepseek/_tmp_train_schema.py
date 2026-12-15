import pandas as pd

df = pd.read_parquet('data/train.parquet')
print(df.shape)
print(df.columns.tolist())
print(df.head(1).iloc[:, :8].to_string())
