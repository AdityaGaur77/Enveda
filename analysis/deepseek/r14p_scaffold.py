import pandas as pd, os, numpy as np
W = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work'
lk = pd.read_parquet(os.path.join(W,'r14p_lotus_keys.parquet'))
plant=set(lk.index[lk.plant_any]); nonplant=set(lk.index[lk.nonplant_only])
def cls(k): return 'plant' if k in plant else ('nonplant' if k in nonplant else 'absent')
SUP=lk['superclass']; PATH=lk['pathway']
# plant share per superclass / pathway
tmp = lk.assign(pc=lk.plant_any.astype(int), nc=lk.nonplant_only.astype(int))
for col in ['pathway','superclass']:
    t = tmp.groupby(col).agg(n=('pc','size'), plant=('pc','sum'), nonplant=('nc','sum'))
    t['plant_share'] = t.plant/t.n; t['nonplant_share']=t.nonplant/t.n
    print('===',col); print(t.sort_values('n',ascending=False).head(25).to_string())

for nm in ['v69','np209']:
    d = pd.read_csv(os.path.join(W,f'r14p_{nm}_anat.csv'))
    print(f'\n===== {nm} leader class x superclass (top)')
    t = d.groupby(['lead_cls','lead_sup'], dropna=False).agg(n=('qk','size'), truth_at1=('truth_rank',lambda s:(s<=1).sum())).sort_values('n',ascending=False)
    print(t.head(25).to_string())
    print('\n-- leaders with uninformative class, truth rank dist')
    print(d[d.lead_cls=='nonplant'][['qk','leader','lead_sup','lead_norg','truth_cls','truth_rank','alt','alt_rank','alt_is_truth']].to_string())
