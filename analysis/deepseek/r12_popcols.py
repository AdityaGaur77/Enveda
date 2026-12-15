import pandas as pd

p = r'ext/dmitriigluzdov__casmi26-pubchem-popularity-prior/pool_popularity.csv'
df = pd.read_csv(p, nrows=5)
print('COLUMNS:', list(df.columns))
print(df.to_string())
import os
print('rows (file size MB):', round(os.path.getsize(p) / 1e6, 1))
