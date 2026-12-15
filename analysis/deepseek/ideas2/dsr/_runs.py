import sys, glob, os
import pandas as pd, numpy as np
sys.stdout.reconfigure(encoding='utf-8')
frames = []
for d in sorted(glob.glob('work/out_v69-fair*')):
    f = os.path.join(d, 'rank_rows.parquet')
    if os.path.exists(f):
        x = pd.read_parquet(f)[['mid', 'smiles', 'key', 'final_rank', 'is_truth', 'shard']]
        x['run'] = os.path.basename(d)
        frames.append(x)
R = pd.concat(frames, ignore_index=True)
print(R.groupby('run').agg(rows=('mid', 'size'), mids=('mid', 'nunique')).to_string())
print('mids total', R.mid.nunique())
g = R.groupby(['run', 'mid'])
print('rows per (run,mid):', g.size().describe().to_dict())
print('truths per (run,mid):', g.is_truth.sum().value_counts().to_dict())
print('dup final_rank within (run,mid):',
      g.final_rank.apply(lambda s: s.duplicated().sum()).sum())
print('rank range', R.final_rank.min(), R.final_rank.max())
print('shard sample', R.shard.dropna().unique()[:5])
# do runs agree on truth smiles for a mid?
t = R[R.is_truth == 1]
print('truth per run per mid', t.groupby(['run', 'mid']).size().value_counts().to_dict())
