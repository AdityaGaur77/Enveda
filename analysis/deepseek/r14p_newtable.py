import pandas as pd, os
D = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\p524_kaggle_out\natural_product_knowledge_table'
W = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work'
npd = pd.read_parquet(os.path.join(D,'natural_products.parquet'))
print(npd.kingdoms.value_counts(dropna=False).head(25).to_string())
print('\nrows with ;', npd.kingdoms.fillna('').str.contains(';').sum())
g = pd.read_parquet(os.path.join(D,'lotus_structure_genus.parquet'))
print('\ngenus kingdoms', g.kingdom.value_counts(dropna=False).to_dict())
# per-ik14 plant presence from genus table
gk = g.groupby('ik14').agg(n_gen=('genus','nunique'), n_plant=('kingdom', lambda s:(s=='Archaeplastida').sum()),
                           n_fungi=('kingdom',lambda s:(s=='Fungi').sum()), n_meta=('kingdom',lambda s:(s=='Metazoa').sum()))
gk['plant_any']=gk.n_plant>0
gk['nonplant_only']=(gk[['n_fungi','n_meta']].sum(axis=1)>0)&~gk.plant_any
print('genus-table keys', len(gk), 'plant', int(gk.plant_any.sum()), 'nonplant_only', int(gk.nonplant_only.sum()))
# compare with old table
old = pd.read_parquet(os.path.join(W,'r14p_lotus_keys.parquet'))
old_plant=set(old.index[old.plant_any]); old_non=set(old.index[old.nonplant_only])
new_plant=set(gk.index[gk.plant_any]); new_non=set(gk.index[gk.nonplant_only])
print('overlap plant', len(old_plant&new_plant), 'old-only', len(old_plant-new_plant), 'new-only', len(new_plant-old_plant))
# panel truths classification change
pan = pd.read_csv(os.path.join(W,'r14p_panel_anat2.csv'))
tr = pan.drop_duplicates('qk')[['qk','truth_cls']].copy()
def ncls(k):
    if k in new_plant: return 'plant'
    if k in new_non: return 'nonplant'
    return 'absent'
tr['new']=tr.qk.map(ncls)
print(pd.crosstab(tr.truth_cls, tr.new))
print('\n27 old-nonplant truths -> new:', tr[tr.truth_cls=='nonplant'].new.value_counts().to_dict())
print('\n45 old-absent truths -> new:', tr[tr.truth_cls=='absent'].new.value_counts().to_dict())
