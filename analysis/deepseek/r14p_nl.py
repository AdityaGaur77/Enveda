import pandas as pd, os, numpy as np, json
W = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work'
lk = pd.read_parquet(os.path.join(W,'r14p_lotus_keys.parquet'))
plant = set(lk.index[lk.plant_any]); nonplant = set(lk.index[lk.nonplant_only])
def cls(k): return 'plant' if k in plant else ('nonplant' if k in nonplant else 'absent')
c = pd.read_parquet(os.path.join(W,'web1208_v69_cands.parquet'))
tr = c[c.is_truth==1].sort_values(['qk','final_rank']).drop_duplicates('qk').set_index('qk')
lead = c[c.final_rank==1].drop_duplicates('qk').set_index('qk')
nl = lead[lead.skey.map(cls)=='nonplant']
print('nonplant leaders', len(nl))
show = lk.loc[nl.skey.tolist(), ['n_org','n_plant','n_land','n_fungi','n_meta','n_bact','pathway','superclass','formula','smiles']]
show['truth_key'] = tr.skey.reindex(show.index)
show['truth_rank'] = tr.final_rank.reindex(show.index)
show['truth_cls'] = show.truth_key.map(cls)
print(show.to_string(max_colwidth=50))
print()
# fires: lead nonplant, plant in 2-5
for qk in nl.index:
    g = c[c.qk==qk].sort_values('final_rank')
    alts = [(int(r.final_rank), r.skey, int(r.is_truth)) for r in g.itertuples() if 2<=r.final_rank<=5 and cls(r.skey)=='plant']
    print(qk, 'truth', tr.skey.get(qk), tr.final_rank.get(qk), cls(tr.skey.get(qk)), '| alts', alts[:3])
