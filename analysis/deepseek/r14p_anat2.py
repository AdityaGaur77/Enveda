import pandas as pd, os, pickle, numpy as np
W = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work'
lk = pd.read_parquet(os.path.join(W,'r14p_lotus_keys.parquet'))
plant=set(lk.index[lk.plant_any]); nonplant=set(lk.index[lk.nonplant_only])
PATH=lk['pathway'].to_dict(); SUP=lk['superclass'].to_dict(); NORG=lk['n_org'].to_dict()
def cls(k): return 'plant' if k in plant else ('nonplant' if k in nonplant else 'absent')

def from_rows(name):
    s = pickle.load(open(os.path.join(W,name),'rb'))
    rows = []
    for row in s['rows']:
        k = row['keys']; qk = row['qk']
        keys = []
        for x in k:
            if x not in keys: keys.append(x)   # one guess per identity, first position
        if qk not in keys: continue
        tr = keys.index(qk)
        alts=[i for i in range(1,len(keys)) if i<5 and cls(keys[i])=='plant']
        j = alts[0] if alts else None
        rows.append(dict(qk=qk, n=len(keys), leader=keys[0], lead_cls=cls(keys[0]),
            lead_path=PATH.get(keys[0]), lead_sup=SUP.get(keys[0]), lead_norg=NORG.get(keys[0],0),
            truth=qk, truth_cls=cls(qk), truth_rank=tr+1,
            alt=None if j is None else keys[j], alt_rank=0 if j is None else j+1,
            alt_is_truth=0 if j is None else int(keys[j]==qk),
            n_plant_25=sum(cls(x)=='plant' for x in keys[:25]),
            n_nonplant_25=sum(cls(x)=='nonplant' for x in keys[:25]),
            n_absent_25=sum(cls(x)=='absent' for x in keys[:25])))
    return pd.DataFrame(rows)

np209 = from_rows('web1208_np_scores.pkl')
coco = from_rows('web1208_coco_scores.pkl')
for nm, d in (('np209',np209),('coco36',coco)):
    d.to_csv(os.path.join(W,f'r14p_{nm}_anat.csv'), index=False)
    print('==',nm,d.shape,'lead',d.lead_cls.value_counts().to_dict(),'truth',d.truth_cls.value_counts().to_dict(),
          'truth rank',d.truth_rank.value_counts().sort_index().head(6).to_dict())
    for op,sel in (('lead!=plant', d.lead_cls!='plant'), ('lead=nonplant', d.lead_cls=='nonplant'), ('lead=absent', d.lead_cls=='absent')):
        f = d[sel & d.alt.notna()]
        print(' ',op,'fires',len(f),'rescue',int(f.alt_is_truth.sum()),
              'break(truth@1)',int((f.truth_rank<=1).sum()),
              'noop',int(len(f)-f.alt_is_truth.sum()-(f.truth_rank<=1).sum()))
