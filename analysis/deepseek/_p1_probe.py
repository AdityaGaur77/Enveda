import json, os
import pandas as pd
R = r'C:\Users\adity\Downloads\Enveda'
for f in ('analysis/deepseek/work/big_depth_windows.parquet', 'analysis/deepseek/work/big_depth_population.parquet'):
    p = os.path.join(R, f)
    d = pd.read_parquet(p)
    print('==', f, len(d), list(d.columns))
    print(d.head(4).to_string()[:1200])
    for c in d.columns:
        if d[c].dtype == object:
            print('   ', c, d[c].head(3).tolist())
    print()
for f in ('analysis/r1bench/misses.csv', 'analysis/class3/misses.csv'):
    p = os.path.join(R, f)
    if os.path.exists(p):
        d = pd.read_csv(p)
        print('==', f, len(d), list(d.columns))
        print(d.head(3).to_string()[:800])
