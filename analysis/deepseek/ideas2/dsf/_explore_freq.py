import sys
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import pandas as pd, numpy as np
from collections import Counter

frames = []
for k in range(3):
    d = pd.read_parquet(f'work/out_v69-fair{k}/rank_rows.parquet')
    d['shard'] = k
    frames.append(d)
df = pd.concat(frames, ignore_index=True)

# candidate presence across molecules: count for each key how many *other* molecules list it
keymol = df.groupby('key')['mid'].nunique()
df['key_nmol'] = df['key'].map(keymol)
# rank-1 keys
r1 = df[df.sub_rank == 1][['mid', 'key', 'key_nmol', 'formula']].rename(columns={'key':'k1','key_nmol':'n1','formula':'f1'})
tr = df[df.is_truth == 1][['mid', 'key', 'key_nmol', 'sub_rank', 'formula']].rename(columns={'key':'kt','key_nmol':'nt','formula':'ft'})
m = tr.merge(r1, on='mid')
print('pairs', len(m))

for label, sub in [('truth@2-25', m[(m.sub_rank>=2)&(m.sub_rank<=25)]), ('truth@1', m[m.sub_rank==1])]:
    # in truth@1: compare truth(n1) with rank2 candidate
    if label=='truth@1':
        r2 = df[df.sub_rank==2][['mid','key','key_nmol']].rename(columns={'key':'k2','key_nmol':'n2'})
        s = sub.merge(r2, on='mid')
        a, b = s['n1'], s['n2']
    else:
        a, b = sub['nt'], sub['n1']
    print(label, 'n', len(sub), 'mean freq truth-ish', round(a.mean(),2), 'other', round(b.mean(),2),
          'truth lower share', round((a<b).mean(),3), 'higher', round((a>b).mean(),3), 'equal', round((a==b).mean(),3))
    print('   quantiles a', np.quantile(a,[.1,.5,.9]), 'b', np.quantile(b,[.1,.5,.9]))

# does the rank-1 key of one molecule appear as rank-1 elsewhere? (already known: no)
print('rank1 keys', r1.key.nunique(), 'of', len(r1))
# distribution of key_nmol for rank1 vs truth vs all
print('key_nmol quantiles all', df.key_nmol.quantile([.5,.9,.99,1]).tolist())
print('key_nmol rank1 mean', r1.n1.mean(), 'truth mean', tr.nt.mean())
