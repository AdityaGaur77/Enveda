import numpy as np, pandas as pd, os
base=r'C:\Users\adity\Downloads\Enveda'
m=np.load(os.path.join(base,r'analysis\deepseek\r5train\mini\data\timnp_cv500_meta.npz'), allow_pickle=True)
val=set(m['timnp_val_mids'].tolist())
ex=m['train_exclude_mask']
cv=m['cv_train_mask']
mol=pd.read_parquet(os.path.join(base,r'analysis\deepseek\r5train\mini\data\mol_meta.parquet'))
# in_train but excluded from cv_train (held out) and not in val1000/quarantine?
held_out_train = mol[(mol['in_train']==1) & ex & (~mol.index.isin(val))]
print('held_out_train (in_train, excluded, not val99):', len(held_out_train))
print(held_out_train['split'].value_counts().to_dict())
print('src', held_out_train['src'].value_counts().to_dict())
# also quarantine/val1000 are excluded
print('quarantine in mini', (mol['split']=='quarantine').sum())
print('val split in mini', (mol['split']=='val').sum())
# so total held out from cv training = val99 + quarantine? + others excluded by scaffold
held_all = mol[ex & (mol['in_train']==1)]
print('all in_train excluded from cv:', len(held_all))
print(held_all['split'].value_counts().to_dict())
# But are quarantine/val1000 timsTOF NPs? 
q=mol[mol['split']=='quarantine']
print('quarantine src', q['src'].value_counts().to_dict())
print('quarantine is_np', q['is_np'].value_counts().to_dict())
# check tims for quarantine
sm=np.load(os.path.join(base,r'analysis\deepseek\r5train\mini\data\spec_meta.npz'))
spec_is_tims=np.load(os.path.join(base,r'analysis\deepseek\r5train\mini\data\spec_is_tims.npy'))
mol_idx=sm['mol_idx']
tims_mols=set(np.unique(mol_idx[spec_is_tims==1]).tolist())
print('quarantine with tims', sum(1 for x in q.index if x in tims_mols))
