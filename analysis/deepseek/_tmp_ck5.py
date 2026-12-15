import os, glob
base=r'C:\Users\adity\Downloads\Enveda'
for p in [
    os.path.join(base,'ext','jnliang__casmi26-scorers-training-code','timnp_cv500_meta.npz'),
    os.path.join(base,'data','timnp_cv500_meta.npz'),
    os.path.join(base,'analysis','deepseek','work','timnp_cv500_meta.npz'),
]:
    print(p, os.path.exists(p))
for p in glob.glob(os.path.join(base,'**','timnp_cv500_meta.npz'), recursive=True):
    print('FOUND',p)
for p in glob.glob(os.path.join(base,'**','spec_is_tims.npy'), recursive=True):
    print('FOUND2',p)
# also look for scorer_v2_next_data
for p in glob.glob(os.path.join(base,'**','mol_meta.parquet'), recursive=True):
    print('FOUND3',p)
