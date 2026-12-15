import numpy as np, pandas as pd

F = pd.read_csv('analysis/deepseek/work/an_cols_fuse_e1pop.csv')
R = 'work'
rks = pd.concat([pd.read_parquet(f'{R}/out_v69-fair{k}/rank_rows.parquet') for k in range(3)], ignore_index=True)
e1 = pd.concat([pd.read_parquet(f'{R}/out_v69-fair{k}/eng1_rows.parquet') for k in range(3)], ignore_index=True)
e1 = e1.drop_duplicates(['mid', 'key'], keep='first')
pid = {(m, k): p for m, k, p in zip(e1.mid, e1.key, e1.pid)}
r1 = rks[rks.final_rank == 1][['mid', 'key']].set_index('mid').key
tr = rks[rks.is_truth == 1][['mid', 'key']].groupby('mid').first().key
F['gen_r1'] = [pid.get((m, r1.get(m)), -99) < 0 for m in F.mid]
F['gen_truth'] = [pid.get((m, tr.get(m)), -99) < 0 for m in F.mid]
t = F[F.half == 1]
w = t[(t.base_rank > 1) & (t.new_rank == 1)]
print('test wins', len(w), '| base r1 generated', int(w.gen_r1.sum()), '| truth generated', int(w.gen_truth.sum()))
print(w.groupby(['gen_r1', 'gen_truth']).size().to_dict())
print('losses (base 1 -> new>1)', int(((t.base_rank == 1) & (t.new_rank > 1)).sum()))
d = t.new_rank - t.base_rank
print('position delta counts', d.value_counts().sort_index().to_dict())
