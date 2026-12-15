import pandas as pd, json, pickle
pd.set_option('display.width', 200)
W = 'analysis/deepseek/work/'
F = pd.read_parquet(W+'r13_fires.parquet')
print('r13_fires cols', list(F.columns), F.shape)
print(F.head(10).to_string())
print(F.dtypes)
print()
for c in ('lib','trank','pol','has_mh','half'):
    if c in F: print(c, F[c].describe() if F[c].dtype!=object else F[c].value_counts().head(10).to_dict())
