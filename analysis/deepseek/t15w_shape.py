import pandas as pd, numpy as np, sys
p = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work\an_time_fc\input\test.parquet'
df = pd.read_parquet(p)
print(df.shape)
print(df.columns.tolist())
print(df.head(3).to_string()[:2000])
print('n molecules', df['molecule_id'].nunique())
print(df['adduct'].value_counts().head(12))
print(df['ionization_mode'].value_counts().head(6))
