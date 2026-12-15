import pandas as pd, os, numpy as np
W = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work'
lk = pd.read_parquet(os.path.join(W,'r14p_lotus_keys.parquet'))
plant=set(lk.index[lk.plant_any]); nonplant=set(lk.index[lk.nonplant_only])
def cls(k): return 'plant' if k in plant else ('nonplant' if k in nonplant else 'absent')
pb = r'C:\Users\adity\Downloads\Enveda\ext\dmitriigluzdov__casmi26-natural-product-panel-benchmark'
mc = pd.read_parquet(os.path.join(pb,'main_candidates.parquet'))
mc['molecule']=mc['molecule'].astype(str)
print('scenarios per molecule', mc.groupby('molecule')['scenario'].nunique().value_counts().to_dict())

def anatomy(g, kcol, rcol, tcol):
    g=g.sort_values([rcol])
    g=g.drop_duplicates(subset=[kcol], keep='first')
    k=g[kcol].tolist(); r=g[rcol].tolist(); t=g[tcol].astype(int).tolist()
    trs=[i for i in range(len(k)) if t[i]]
    tri=min(trs,key=lambda i:r[i]) if trs else None
    alts=[i for i in range(len(k)) if 2<=r[i]<=5 and cls(k[i])=='plant']
    j=alts[0] if alts else None
    return dict(n=len(k), leader=k[0], lead_cls=cls(k[0]), lead_path=lk['pathway'].get(k[0]),
                lead_sup=lk['superclass'].get(k[0]), lead_norg=lk['n_org'].get(k[0],0),
                truth=None if tri is None else k[tri],
                truth_cls='none' if tri is None else cls(k[tri]),
                truth_rank=0 if tri is None else r[tri],
                alt=None if j is None else k[j], alt_rank=0 if j is None else r[j],
                alt_is_truth=0 if j is None else t[j])
rows=[]
for (sc,mol), g in mc.groupby(['scenario','molecule']):
    d=anatomy(g,'candidate_key','rank','is_truth'); d.update(scenario=sc, qk=mol); rows.append(d)
pan=pd.DataFrame(rows)
pan.to_csv(os.path.join(W,'r14p_panel_anat2.csv'), index=False)
print(pan.groupby('scenario').agg(n=('qk','nunique'),
    lp=('lead_cls',lambda s:(s=='plant').sum()), ln=('lead_cls',lambda s:(s=='nonplant').sum()), la=('lead_cls',lambda s:(s=='absent').sum()),
    tp=('truth_cls',lambda s:(s=='plant').sum()), tn=('truth_cls',lambda s:(s=='nonplant').sum()), ta=('truth_cls',lambda s:(s=='absent').sum()),
    tnone=('truth_cls',lambda s:(s=='none').sum())).to_string())
for sc,g in pan.groupby('scenario'):
    f=g[(g.lead_cls=='nonplant')&g.alt.notna()]
    print(sc,'nonplant-lead fires',len(f),'rescue',int(f.alt_is_truth.sum()),'truth@1',int((f.truth_rank<=1).sum()))
    # same set, but restricted to molecules whose truth is plant
    pl=g[g.truth_cls=='plant']
    f2=pl[(pl.lead_cls!='plant')&pl.alt.notna()]
    print('   plant-truth only: fires(any lead!=plant)',len(f2),'rescue',int(f2.alt_is_truth.sum()),'breaks',int((f2.truth_rank<=1).sum()))
print()
n = pan[pan.truth_cls=='nonplant'].drop_duplicates('qk')[['qk','lead_path','lead_sup','lead_norg']]
n['plant']=n.qk.map(lambda k: cls(k))
print('27 nonplant truths (pathway/superclass/n_org):')
print(n.to_string(max_colwidth=40))
