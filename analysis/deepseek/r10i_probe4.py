import gzip, numpy as np, pandas as pd, json
p='ext/lotus/230106_frozen_metadata.csv.gz'
with gzip.open(p,'rt',encoding='utf-8',errors='ignore') as f:
    hdr=f.readline().rstrip('\n')
    print('LOTUS header:', hdr[:800])
    rows=[f.readline().rstrip('\n') for _ in range(2)]
    for r in rows: print('ROW:', r[:500])
d=pd.read_parquet('ext/lotus/lotus_ik14_counts.parquet')
print('\nlotus_ik14_counts', d.shape, list(d.columns)); print(d.head(3).to_string())
a=np.load('ext/lotus/pool_lnorg.npy', mmap_mode='r')
print('pool_lnorg', a.shape, a.dtype, a[:5])
for f in ['pc_mass.npy','pc_off.npy','pc_smiles.npy','pc_ik14.npy']:
    try:
        x=np.load('ext/ahmedberatozer__casmi26-pubchem-tier/'+f, mmap_mode='r')
        print(f, x.shape, x.dtype, x[:3])
    except Exception as e: print(f, 'ERR', e)
for f in ['coco_mass.npy','coco_fp.npy','fp_bits.npy']:
    x=np.load('ext/prvsiyan__coconut-casmi26-candidates/'+f, mmap_mode='r')
    print(f, x.shape, x.dtype, x[:3])
