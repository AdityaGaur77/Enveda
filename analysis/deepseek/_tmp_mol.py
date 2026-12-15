import pandas as pd, numpy as np, os
base=r'C:\Users\adity\Downloads\Enveda'
mol=pd.read_parquet(os.path.join(base,r'analysis\deepseek\r5train\mini\data\mol_meta.parquet'))
print(mol.columns.tolist())
print(mol.head(2).to_dict('records'))
print('is_np', mol['is_np'].value_counts().to_dict())
print('in_train', mol['in_train'].value_counts().to_dict())
print('split', mol['split'].value_counts().to_dict())
print('in_pool', mol['in_pool'].value_counts().to_dict())
print('scaffold sample', mol['scaffold'].head(3).tolist())
# check if enp means enveda-np-examples
# also check spec_is_tims
tims=np.load(os.path.join(base,r'analysis\deepseek\r5train\mini\data\spec_is_tims.npy'))
print('tims', tims.shape, tims.sum())
sm=np.load(os.path.join(base,r'analysis\deepseek\r5train\mini\data\spec_meta.npz'), allow_pickle=True)
print('spec_meta keys', list(sm.keys()))
for k in sm.keys():
    print(k, sm[k].shape, sm[k].dtype)
