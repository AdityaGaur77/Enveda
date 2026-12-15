import pandas as pd, hashlib, numpy as np
R = 'work'
cols = ['mid','smiles','key','formula','final_rank','is_truth','fused_rank','fused_score','v_rank','e_rank','pc_rank','gl','ice','lib_max','pop','gl_main','gl_stock','gl_x0']
rks = []
for k in range(3):
    d = pd.read_parquet(f'{R}/out_v69-fair{k}/rank_rows.parquet')
    d['shard'] = k
    rks.append(d)
rk = pd.concat(rks, ignore_index=True)
print('rank_rows', rk.shape, 'mids', rk.mid.nunique())
g = rk.groupby('mid')
tr = g.apply(lambda x: x.loc[x.is_truth==1,'final_rank'].min() if (x.is_truth==1).any() else 99)
print('truth rank distribution', tr.value_counts().sort_index().to_dict())
r1 = rk[rk.final_rank==1]
print('rank1 rows', len(r1), 'mids', r1.mid.nunique(), 'truth at r1', int(r1.is_truth.sum()))
print('mids with truth not in top25', (tr==99).sum())
iso = pd.read_csv('analysis/deepseek/work/iso75_final.csv')
print('iso75 cols', list(iso.columns), iso.shape)
print(iso.head(3).to_string())
midcol = 'mid' if 'mid' in iso.columns else iso.columns[0]
iso_mids = set(iso[midcol].astype(str))
print('iso mids', len(iso_mids), 'in rank_rows', len(iso_mids & set(rk.mid.astype(str))))
print('truth rank of iso mids', tr.reindex(sorted(iso_mids)).dropna().value_counts().sort_index().to_dict())
# eng1 coverage
e = pd.read_parquet(f'{R}/out_v69-fair0/eng1_rows.parquet')
print('eng1 mids', e.mid.nunique(), 'rows', len(e))
# check whether both truth and r1 in eng1
keys = {}
for k in range(3):
    ee = pd.read_parquet(f'{R}/out_v69-fair{k}/eng1_rows.parquet')
    ee['shard']=k
    keys[k]=ee
eall = pd.concat(keys.values(), ignore_index=True)
print('eng1 all', eall.shape, 'mids per shard', [keys[k].mid.nunique() for k in range(3)])
# for each mid, is truth key present?
trkeys = rk[rk.is_truth==1][['mid','key']].drop_duplicates()
r1keys = rk[rk.final_rank==1][['mid','key']].drop_duplicates()
e2 = eall.drop_duplicates(['mid','key'])
print('truth keys in eng1', len(trkeys.merge(e2[['mid','key']], on=['mid','key'])), '/', len(trkeys))
print('r1 keys in eng1', len(r1keys.merge(e2[['mid','key']], on=['mid','key'])), '/', len(r1keys))
both = trkeys.merge(r1keys, on='mid', suffixes=('_t','_r'))
both_m = both.merge(e2[['mid','key']].rename(columns={'key':'key_t'}), left_on=['mid','key_t'], right_on=['mid','key_t'])
print('mids with both truth and r1 in eng1', both_m.merge(e2[['mid','key']].rename(columns={'key':'key_r'}), left_on=['mid','key_r'], right_on=['mid','key_r']).shape)
