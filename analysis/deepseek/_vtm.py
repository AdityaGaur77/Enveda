import sys, io, pandas as pd
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
R = r'C:\Users\adity\Downloads\Enveda'
p = R + r'\work\visible_test_matched.parquet'
df = pd.read_parquet(p)
print(df.shape)
print(df.dtypes)
print(df.head(10).to_string()[:3000])
print()
for c in df.columns:
    print(c, df[c].nunique(), df[c].isna().sum())
