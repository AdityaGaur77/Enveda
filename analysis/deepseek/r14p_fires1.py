import pandas as pd, os, numpy as np
W = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work'
pb = r'C:\Users\adity\Downloads\Enveda\ext\dmitriigluzdov__casmi26-natural-product-panel-benchmark'
lk = pd.read_parquet(os.path.join(W,'r14p_lotus_keys.parquet'))
plant = set(lk.index[lk.plant_any])
nonplant = set(lk.index[lk.nonplant_only])
both = set(lk.index[(lk.n_plant>0) & (lk[['n_fungi','n_meta','n_bact']].sum(axis=1)>0)])
fungi = set(lk.index[(lk.n_fungi>0) & (lk.n_plant==0)])
meta  = set(lk.index[(lk.n_meta>0) & (lk.n_plant==0)])
bact  = set(lk.index[(lk.n_bact>0) & (lk.n_plant==0)])
print('sizes plant/nonplant/both', len(plant), len(nonplant), len(both))

mc = pd.read_parquet(os.path.join(pb,'main_candidates.parquet'))
print('scenarios', mc.scenario.value_counts().to_dict())
print('ranks', mc.groupby('scenario')['rank'].agg(['min','max','count']).to_string())

def cls(k):
    if k in plant: return 'plant'
    if k in nonplant: return 'nonplant'
    return 'absent'

for sc, g in mc.groupby('scenario'):
    truth = g[g.is_truth].drop_duplicates('molecule').set_index('molecule')
    tr_cls = truth.candidate_key.map(cls)
    print(f'\n=== {sc}: molecules {g.molecule.nunique()}, truth cls {tr_cls.value_counts().to_dict()}')
    n_rank = g.groupby('molecule')['rank'].max()
    print('list len distribution', n_rank.value_counts().head().to_dict())
    # leader class + truth rank
    lead = g[g['rank']==1].set_index('molecule')['candidate_key'].map(cls)
    trank = truth['rank']
    print('leader cls', lead.value_counts().to_dict())
    print('truth rank', trank.value_counts().sort_index().head(10).to_dict())
    # fire: leader not plant, plant in ranks 2-5
    alt = g[(g['rank'].between(2,5))]
    alt_plant = alt.groupby('molecule')['candidate_key'].apply(lambda s: any(cls(k)=='plant' for k in s))
    fires = set(lead.index[(lead!='plant') & alt_plant.reindex(lead.index).fillna(False)])
    print('FIRES leader!=plant & plant in 2-5:', len(fires), '/', g.molecule.nunique())
    # of fires: truth is that plant alt? truth in 2-5 and plant?
    fs = trank.reindex(list(fires))
    print('  fire truth rank <=1:', int((fs<=1).sum()), ' 2-5:', int(((fs>1)&(fs<=5)).sum()), '>5:', int((fs>5).sum()))
    # truthful plant alt in 2-5 membership
    plant_alts = alt[alt.candidate_key.map(lambda k: cls(k)=='plant')]
    tr_alt = plant_alts[plant_alts.is_truth]
    print('  fires where truth is a plant alt in 2-5:', tr_alt.molecule.nunique())
