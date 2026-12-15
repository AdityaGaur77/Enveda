import pandas as pd, os, numpy as np, json
W = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work'
lk = pd.read_parquet(os.path.join(W,'r14p_lotus_keys.parquet'))
plant = set(lk.index[lk.plant_any]); nonplant = set(lk.index[lk.nonplant_only])
both = set(lk.index[(lk.n_plant>0) & (lk[['n_fungi','n_meta','n_bact']].sum(axis=1)>0)])
CLASS = {}
def cls(k):
    if k in plant: return 'plant'
    if k in nonplant: return 'nonplant'
    return 'absent'
PATH = lk['pathway'].to_dict(); SUP = lk['superclass'].to_dict()
NORG = lk['n_org'].to_dict()

def anatomy(g, qcol, kcol, rcol, tcol):
    g = g.sort_values([qcol, rcol])
    rows = []
    for qk, gg in g.groupby(qcol):
        gg = gg.drop_duplicates(subset=[kcol], keep='first')  # one entry per identity, first rank
        k = gg[kcol].tolist(); r = gg[rcol].tolist(); t = gg[tcol].astype(int).tolist()
        trs = [i for i in range(len(k)) if t[i]]
        tr_i = min(trs, key=lambda i: r[i]) if trs else None
        alts = [i for i in range(len(k)) if 2 <= r[i] <= 5 and cls(k[i]) == 'plant']
        j = alts[0] if alts else None
        rows.append(dict(
            qk=qk, n=len(k), leader=k[0], lead_cls=cls(k[0]),
            lead_path=PATH.get(k[0]), lead_sup=SUP.get(k[0]), lead_norg=NORG.get(k[0], 0),
            truth=None if tr_i is None else k[tr_i],
            truth_cls='none' if tr_i is None else cls(k[tr_i]),
            truth_rank=0 if tr_i is None else r[tr_i],
            alt=None if j is None else k[j],
            alt_rank=0 if j is None else r[j],
            alt_is_truth=0 if j is None else t[j],
            n_plant_25=sum(cls(x) == 'plant' for x in k[:25]),
            n_nonplant_25=sum(cls(x) == 'nonplant' for x in k[:25]),
            n_absent_25=sum(cls(x) == 'absent' for x in k[:25]),
        ))
    return pd.DataFrame(rows)

c = pd.read_parquet(os.path.join(W,'web1208_v69_cands.parquet'))
v = anatomy(c, 'qk', 'skey', 'final_rank', 'is_truth')
v.to_csv(os.path.join(W,'r14p_v69_anat.csv'), index=False)
print('v69', v.shape)
print(v.lead_cls.value_counts().to_dict(), v.truth_cls.value_counts().to_dict())

pb = r'C:\Users\adity\Downloads\Enveda\ext\dmitriigluzdov__casmi26-natural-product-panel-benchmark'
mc = pd.read_parquet(os.path.join(pb,'main_candidates.parquet'))
mc['molecule'] = mc['molecule'].astype(str)
pan = anatomy(mc, 'molecule', 'candidate_key', 'rank', 'is_truth')
pan['scenario'] = mc.drop_duplicates('molecule').set_index('molecule')['scenario'].reindex(pan.qk).values if False else None
scmap = mc.groupby('molecule')['scenario'].first()
pan['scenario'] = pan.qk.map(scmap)
pan.to_csv(os.path.join(W,'r14p_panel_anat.csv'), index=False)
print('panel', pan.shape)
print(pan.groupby('scenario').agg(n=('qk','nunique'), lead_plant=('lead_cls', lambda s:(s=='plant').sum()),
      lead_nonplant=('lead_cls', lambda s:(s=='nonplant').sum()), lead_absent=('lead_cls', lambda s:(s=='absent').sum()),
      truth_plant=('truth_cls', lambda s:(s=='plant').sum()), truth_nonplant=('truth_cls', lambda s:(s=='nonplant').sum()),
      truth_absent=('truth_cls', lambda s:(s=='absent').sum())).to_string())
print()
for sc, g in pan.groupby('scenario'):
    fires_np = g[(g.lead_cls=='nonplant') & (g.alt.notna())]
    fires_abs = g[(g.lead_cls=='absent') & (g.alt.notna())]
    print(sc, 'fires lead=nonplant', len(fires_np), 'rescue', int(fires_np.alt_is_truth.sum()),
          '| fires lead=absent', len(fires_abs), 'rescue', int(fires_abs.alt_is_truth.sum()),
          '| truth@1 in absent fires', int((fires_abs.truth_rank<=1).sum()))
