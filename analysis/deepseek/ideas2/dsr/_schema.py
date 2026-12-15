import pandas as pd, glob, sys
sys.stdout.reconfigure(encoding='utf-8')
for d in ['work/out_v69-fair0','work/out_v69-fair1','work/out_v69-fair2']:
    fs = glob.glob(d+'/*.parquet')
    print(d, [f.split('\\')[-1].split('/')[-1] for f in fs])
p = 'work/out_v69-fair0/rank_rows.parquet'
df = pd.read_parquet(p)
print(df.shape)
print(list(df.columns))
print(df.head(3).T.to_string()[:6000])
