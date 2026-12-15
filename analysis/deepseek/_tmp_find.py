import os, glob
base=r'C:\Users\adity\Downloads\Enveda'
# find any npz/parquet that might be scorer data
for pat in ['**/spec_meta.npz','**/mol_meta.parquet','**/val_candidates*n*.npz','**/timnp*summary*']:
    for p in glob.glob(os.path.join(base,pat), recursive=True):
        print(p)
# also check r5train
for root,dirs,files in os.walk(os.path.join(base,'analysis','deepseek','r5train')):
    for fn in files:
        print('R5T', os.path.join(root,fn).replace(base+'\\',''))
