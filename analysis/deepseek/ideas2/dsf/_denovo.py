import sys, json, os
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import pandas as pd
for p in ['work/denovo/cands.parquet','work/denovo/cands_graft.parquet','work/denovo/products.parquet']:
    if os.path.exists(p):
        d=pd.read_parquet(p)
        print('==',p,d.shape)
        print(d.columns.tolist())
        print(d.head(3).to_string()[:1500])
    else:
        print('missing',p)
print('\n=== genrank report keys')
r=json.load(open('work/genrank/report.json'))
print(json.dumps(r,indent=1)[:4000])
