import numpy as np, pandas as pd, os, json
base=r'C:\Users\adity\Downloads\Enveda'
p=os.path.join(base,r'analysis\deepseek\r5train\mini\data\timnp_cv500_meta.npz')
m=np.load(p, allow_pickle=True)
print(list(m.keys()))
for k in m.keys():
    v=m[k]
    print(k, v.shape, v.dtype)
# mol meta
mol=pd.read_parquet(os.path.join(base,r'analysis\deepseek\r5train\mini\data\mol_meta.parquet'))
print('mol_meta cols', mol.columns.tolist()[:20])
print('mol_meta len', len(mol))
# how many timnp val mids
val=m['timnp_val_mids']
print('val mids', len(val), val[:5])
# check has_tims / is_enp in mol meta
for c in ['has_tims','is_enp','is_np','in_train','scaffold','formula','mass','smiles','inchikey14','ik14','split']:
    if c in mol.columns:
        print('col',c)
# summary
s=os.path.join(base,r'analysis\deepseek\r5train\mini\data')
for fn in sorted(os.listdir(s)):
    print('DATAFILE', fn, os.path.getsize(os.path.join(s,fn)))
