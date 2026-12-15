import os, json
import pandas as pd, numpy as np
R = r'C:\Users\adity\Downloads\Enveda'
p=os.path.join(R,'work/hardbench/baseline_report.json')
j=json.load(open(p)); print(json.dumps(j,indent=1)[:3000])
d=pd.read_parquet(os.path.join(R,'work/hardbench/baseline_ranks.parquet'))
print('== ranks', len(d), list(d.columns)); print(d.head(5).to_string()[:1200])
