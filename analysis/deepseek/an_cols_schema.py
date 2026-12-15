import pandas as pd, sys
base = 'work/out_v69-fair0'
for p in [base+'/rank_rows.parquet', base+'/eng1_rows.parquet']:
    d = pd.read_parquet(p)
    print(p, d.shape)
    for c in d.columns:
        print('  ', c, str(d[c].dtype))
