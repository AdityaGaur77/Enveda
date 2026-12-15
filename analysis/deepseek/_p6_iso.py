import os, json
import pandas as pd, numpy as np
R = r'C:\Users\adity\Downloads\Enveda'
d=pd.read_csv(os.path.join(R,'work/class3/misses.csv'))
print('== class3 misses', len(d), list(d.columns)); print(d.head(4).to_string()[:1000])
j=json.load(open(os.path.join(R,'work/isobench/bench.json')))
print('== isobench type', type(j).__name__, len(j))
if isinstance(j,list):
    r=j[0]
elif isinstance(j,dict):
    print('keys', list(j.keys())[:10])
    first=list(j.items())[0]
    print('first key', first[0], type(first[1]).__name__)
    r=first[1] if isinstance(first[1],dict) else j
print('rec', type(r).__name__)
if isinstance(r,dict):
    print('rec keys', list(r.keys()))
    for k,v in r.items():
        s=str(v)
        print(' ',k,type(v).__name__, s[:200])
