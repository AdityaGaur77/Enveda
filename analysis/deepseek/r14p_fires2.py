import pandas as pd, os, numpy as np, pickle, json
W = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work'
lk = pd.read_parquet(os.path.join(W,'r14p_lotus_keys.parquet'))
plant = set(lk.index[lk.plant_any]); nonplant = set(lk.index[lk.nonplant_only])
def cls(k): return 'plant' if k in plant else ('nonplant' if k in nonplant else 'absent')

# ---- v69 bench ----
cands = pd.read_parquet(os.path.join(W,'web1208_v69_cands.parquet'))
q = pd.read_parquet(os.path.join(W,'web1208_v69_q.parquet'))
print('v69 cands', cands.shape, 'queries', len(q))
print('ranks per query', cands.groupby('qk')['final_rank'].max().describe())
# dedupe truth rows per query: first truth by final_rank
tr = cands[cands.is_truth==1].sort_values(['qk','final_rank']).drop_duplicates('qk').set_index('qk')
print('truth rank dist', tr['final_rank'].value_counts().sort_index().to_dict())
trcls = tr.skey.map(cls)
print('truth cls', trcls.value_counts().to_dict())
lead = cands[cands.final_rank==1].drop_duplicates('qk').set_index('qk')
leadcls = lead.skey.map(cls)
print('leader cls', leadcls.value_counts().to_dict())
# per query top25
fired = {}
for qk, g in cands.groupby('qk'):
    g = g.sort_values('final_rank')
    k = g.skey.tolist(); r = g.final_rank.tolist()
    alt = [i for i in range(len(k)) if 2 <= r[i] <= 5 and cls(k[i])=='plant']
    if cls(k[0]) != 'plant' and alt:
        j = alt[0]
        fired[qk] = dict(lead_cls=cls(k[0]), jrank=r[j], alt_is_truth=int(g.is_truth.iloc[j]),
                         truth_rank=int(tr['final_rank'].get(qk, 0)), truth_cls=cls(tr.skey.get(qk,'')),
                         lead_key=k[0], alt_key=k[j],
                         n_plant_25=sum(cls(x)=='plant' for x in k[:25]))
print('\nv69 FIRES (lead!=plant & plant in r2-5):', len(fired), '/', cands.qk.nunique())
fc = pd.DataFrame(fired).T
print(fc['lead_cls'].value_counts().to_dict())
print('truth rank among fires', fc['truth_rank'].value_counts().sort_index().to_dict())
print('alt is truth', fc['alt_is_truth'].astype(int).sum(), '/', len(fc))
# operator: only nonplant leaders
f2 = {k:v for k,v in fired.items() if v['lead_cls']=='nonplant'}
print('fires lead=nonplant:', len(f2), ' alt is truth', sum(v['alt_is_truth'] for v in f2.values()))
# operator: only absent leaders
f3 = {k:v for k,v in fired.items() if v['lead_cls']=='absent'}
print('fires lead=absent:', len(f3), ' alt is truth', sum(v['alt_is_truth'] for v in f3.values()))
# truth among plant-alt fires: how many lists where truth is a plant alt in 2-5 and which rank
tp = []
for qk, g in cands.groupby('qk'):
    g = g.sort_values('final_rank')
    alts = [(int(row.final_rank), row.skey) for row in g.itertuples() if 2 <= row.final_rank <= 5 and cls(row.skey)=='plant']
    if alts:
        truthrows = g[g.is_truth==1]
        for row in truthrows.itertuples():
            if 2 <= row.final_rank <= 5 and cls(row.skey)=='plant':
                tp.append((qk, int(row.final_rank), row.skey))
                break
print('lists with any plant alt in 2-5:', sum(1 for qk,g in cands.groupby('qk')
      if any(2<=row.final_rank<=5 and cls(row.skey)=='plant' for row in g.itertuples())))
print('lists where truth is such a plant alt:', len(tp))
print(pd.Series([r for _,r,_ in tp]).value_counts().sort_index().to_dict())
json.dump({k:{kk:(int(vv) if isinstance(vv,(np.integer,bool)) else vv) for kk,vv in v.items()} for k,v in fired.items()},
          open(os.path.join(W,'r14p_v69_fires.json'),'w'), indent=1)
