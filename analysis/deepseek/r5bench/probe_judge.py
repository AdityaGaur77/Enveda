import os
import numpy as np
import pandas as pd

R = r'C:\Users\adity\Downloads\Enveda'
rk = pd.concat([pd.read_parquet(os.path.join(R, 'work', f'out_v69-fair{k}', 'rank_rows.parquet')).assign(shard=k) for k in (0, 1, 2)])
print('rows', len(rk), 'mols', rk.mid.nunique())
for c in ('gl', 'ice', 'lib_max', 'pop', 'gl_main', 'gl_stock', 'gl_x0'):
    v = rk[c]
    print(f'{c:9s} non-null {v.notna().sum():5d}  mols-with {rk.loc[v.notna(), "mid"].nunique():4d}')
print('sub_rank range', rk.sub_rank.min(), rk.sub_rank.max(), 'final_rank', rk.final_rank.min(), rk.final_rank.max())
print('is_truth count', rk.is_truth.sum())
print('src counts', rk.src.value_counts().to_dict())
# same-formula vs leader share
rk2 = rk.sort_values(['mid', 'fused_rank'])
same = 0; tot = 0
for mid, g in rk2.groupby('mid'):
    lf = g.formula.iloc[0]
    tot += len(g) - 1
    same += (g.formula.iloc[1:] == lf).sum()
print('same-formula rows vs leader:', same, '/', tot)
# keys distinct per mol
print('mols with duplicate keys in list:', sum(g.key.nunique() < len(g) for _, g in rk.groupby('mid')))
# leader truth rate
lt = rk[rk.fused_rank == 1]
print('leader-is-truth:', lt.is_truth.sum(), '/', len(lt))
# sub_rank == 1 rows
sr1 = rk[rk.sub_rank == 1]
print('sub_rank1 rows:', len(sr1), 'truth:', sr1.is_truth.sum())
# relationship fused_rank vs sub_rank vs final_rank
print((rk.fused_rank == rk.final_rank).mean(), 'fused==final')
print((rk.sub_rank == rk.final_rank).mean(), 'sub==final')
