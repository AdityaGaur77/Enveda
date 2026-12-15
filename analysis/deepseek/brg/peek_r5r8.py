import pandas as pd, json, pickle
pd.set_option('display.width', 250)
W = 'analysis/deepseek/work/'
for f in ['r5_clean150.parquet', 'r8_tims_held_meta.parquet', 'r8_tims_queries.parquet']:
    d = pd.read_parquet(W+f)
    print('='*20, f, d.shape)
    print(list(d.columns))
    print(d.head(3).to_string())
    print(d.dtypes.to_dict())
    print()
