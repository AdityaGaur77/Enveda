import pandas as pd, os, json
base=r'C:\Users\adity\Downloads\Enveda'
# r9 san tims
p=os.path.join(base,'analysis/deepseek/work/r9_san_tims.csv')
if os.path.exists(p):
    r=pd.read_csv(p)
    print('rows',len(r))
    for a in ['san','pop','sp']:
        print(a, 'median', r[a].median(), ' '.join(f'top{k}:{(r[a]<=k).mean():.3f}' for k in (25,100,300,600,1000)))
    print(r.head().to_dict('records')[0])
else:
    print('no r9_san_tims.csv')
# sanpier split manifest
m=os.path.join(base,'ext/sanpier__casmi-spectrum-model-v1/spectrum_split_manifest.parquet')
print('manifest exists', os.path.exists(m))
if os.path.exists(m):
    df=pd.read_parquet(m)
    print(df.columns.tolist())
    print(df.head(2).to_dict('records'))
# molecules
m2=os.path.join(base,'ext/sanpier__casmi-spectrum-model-v1/molecules.parquet')
print('molecules exists', os.path.exists(m2))
if os.path.exists(m2):
    df2=pd.read_parquet(m2)
    print(df2.columns.tolist()[:10], len(df2))
    print(df2.head(1).to_dict('records'))
