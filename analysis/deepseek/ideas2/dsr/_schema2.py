import pandas as pd, sys
sys.stdout.reconfigure(encoding='utf-8')
for f in ['work/out_v69-fair0/eng1_rows.parquet']:
    df = pd.read_parquet(f)
    print(f, df.shape)
    print(list(df.columns))
    print(df.head(2).T.to_string()[:7000])
