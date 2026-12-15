import numpy as np, pandas as pd, os, json
base=r'C:\Users\adity\Downloads\Enveda'
m=np.load(os.path.join(base,r'analysis\deepseek\r5train\mini\data\timnp_cv500_meta.npz'), allow_pickle=True)
val=m['timnp_val_mids']
mol=pd.read_parquet(os.path.join(base,r'analysis\deepseek\r5train\mini\data\mol_meta.parquet'))
v=mol.loc[val]
print(v['split'].value_counts().to_dict())
print(v['src'].value_counts().to_dict() if 'src' in v.columns else 'no src')
print(v['is_np'].value_counts().to_dict())
print(v['in_train'].value_counts().to_dict())
# load spec meta to see which are tims/enp
sm=np.load(os.path.join(base,r'analysis\deepseek\r5train\mini\data\spec_meta.npz'))
spec_is_tims=np.load(os.path.join(base,r'analysis\deepseek\r5train\mini\data\spec_is_tims.npy'))
# map mol_idx
mol_idx=sm['mol_idx']
tims_mols=set(np.unique(mol_idx[spec_is_tims==1]).tolist())
print('val in tims_mols', sum(1 for x in val if x in tims_mols))
# enp?
is_np_lib=sm['is_np_lib']
enp_mols=set(np.unique(mol_idx[is_np_lib==1]).tolist())
print('val in enp_mols', sum(1 for x in val if x in enp_mols))
# show a few
print(v[['ik14','smiles','formula','mass','scaffold','split']].head(3).to_dict('records'))
# also check the train_exclude_mask
ex=m['train_exclude_mask']
cv=m['cv_train_mask']
print('exclude', ex.sum(), 'cv_train', cv.sum(), 'total', len(ex))
print('val in exclude', ex[val].sum(), 'val in cv_train', cv[val].sum())
