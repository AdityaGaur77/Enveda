import os, json
import pandas as pd, numpy as np
R = r'C:\Users\adity\Downloads\Enveda'
S1 = pd.read_parquet(os.path.join(R,'analysis/deepseek/work/big_presence_stage1_mols.parquet'))
print('stage1', len(S1), 'class3', int(S1.class3.sum()), 'by lib', S1.groupby('class3').size().to_dict())
print(S1[S1.class3].groupby('inst').size().to_dict())
for f in ['analysis/class3/misses.csv','analysis/r1bench/misses.csv']:
    p=os.path.join(R,f)
    if os.path.exists(p):
        d=pd.read_csv(p)
        print('==',f,len(d),list(d.columns))
        print(d.head(4).to_string()[:900]); print()
# r1bench files
for f in ['analysis/r1bench/bench.json','work/isobench/bench.json']:
    p=os.path.join(R,f)
    if os.path.exists(p):
        print('==',f,os.path.getsize(p))
