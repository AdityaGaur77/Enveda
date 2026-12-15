import os, json
base=r'C:\Users\adity\Downloads\Enveda'
# check pc files
inp=os.path.join(base,'analysis/deepseek/work/an_time_e2e/input')
for fn in os.listdir(inp):
    print(fn)
# sanpier manifest splits
import pandas as pd
m=pd.read_parquet(os.path.join(base,'ext/sanpier__casmi-spectrum-model-v1/spectrum_split_manifest.parquet'))
print(m['split'].value_counts().to_dict())
# molecules split
mol=pd.read_parquet(os.path.join(base,'ext/sanpier__casmi-spectrum-model-v1/molecules.parquet'))
print(mol['split'].value_counts().to_dict())
