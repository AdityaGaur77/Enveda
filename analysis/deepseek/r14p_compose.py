import pandas as pd, os, numpy as np, pyarrow.parquet as pq
W = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work'
lk = pd.read_parquet(os.path.join(W,'r14p_lotus_keys.parquet'))
plant=set(lk.index[lk.plant_any]); nonplant=set(lk.index[lk.nonplant_only])
def cls(k): return 'plant' if k in plant else ('nonplant' if k in nonplant else 'absent')

# overlap
v69 = pd.read_csv(os.path.join(W,'r14p_v69_anat.csv'))
n209 = pd.read_csv(os.path.join(W,'r14p_np209_anat.csv'))
print('v69',len(v69),'np209',len(n209),'overlap',len(set(v69.qk)&set(n209.qk)))
both = set(v69.qk)&set(n209.qk)
print('in overlap, truth rank agree:', (v69.set_index('qk').truth_rank.reindex(list(both)).values==n209.set_index('qk').truth_rank.reindex(list(both)).values).mean())

# enveda-np-examples composition from train.parquet
tp = r'C:\Users\adity\Downloads\Enveda\data\train.parquet'
t = pq.read_table(tp, columns=['ingest_lib','inchikey14','normalized_smiles']).to_pandas()
print('train rows', t.shape, t.ingest_lib.value_counts().to_dict())
for lib in ['enveda-np-examples','enveda-180']:
    d = t[t.ingest_lib==lib].drop_duplicates('inchikey14')
    c = d.inchikey14.map(cls)
    print(lib, len(d), c.value_counts().to_dict(), 'plant share %.3f' % (c=='plant').mean())
    print('  first keys', d.inchikey14.head(5).tolist())
