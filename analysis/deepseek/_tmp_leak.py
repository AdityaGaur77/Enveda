import pandas as pd, numpy as np
q=pd.read_parquet(r'C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/r8_tims_queries.parquet')
man=pd.read_parquet(r'C:/Users/adity/Downloads/Enveda/ext/sanpier__casmi-spectrum-model-v1/spectrum_split_manifest.parquet')
mol=pd.read_parquet(r'C:/Users/adity/Downloads/Enveda/ext/sanpier__casmi-spectrum-model-v1/molecules.parquet')
# manifest has key, split (train/validation/test etc)
print(man.columns.tolist())
print(man['split'].value_counts().to_dict())
# join
m=man.drop_duplicates('key').set_index('key')['split']
q2=q.copy()
q2['sanpier_split']=q2['key'].map(m)
print(q2['sanpier_split'].value_counts(dropna=False).to_dict())
# also check molecules split
mm=mol.drop_duplicates('key').set_index('key')['split']
q2['sanpier_mol_split']=q2['key'].map(mm)
print('mol split', q2['sanpier_mol_split'].value_counts(dropna=False).to_dict())
q2.to_csv(r'C:/Users/adity/Downloads/Enveda/analysis/deepseek/work/r9_sanpier_leak.csv', index=False)
print('saved')
