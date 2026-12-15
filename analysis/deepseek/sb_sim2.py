"""Which rank column is the submitted list? Compare truth rows with sim_ranks.csv."""
import glob
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
fs = sorted(glob.glob(str(ROOT / 'work/out_v66-sim*/rank_rows.parquet')))
d = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
rk = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(str(ROOT / 'work/out_v66-sim*/sim_ranks.csv')))],
               ignore_index=True)
print('rank_rows', len(d), 'mids', d.mid.nunique(), 'sim_ranks', len(rk))
print('rows/mol', d.groupby('mid').size().describe().round(1).to_dict())
print('rows/mol value counts', d.groupby('mid').size().value_counts().sort_index().to_dict())
t = d[d.is_truth == 1].set_index('mid')
m = rk.set_index('mid').join(t[['fused_rank', 'final_rank', 'v_rank', 'e_rank', 'pc_rank', 'sub_rank']])
for c in ('final_rank', 'sub_rank', 'fused_rank', 'v_rank', 'e_rank', 'pc_rank'):
    ok = (m['rank'] == m[c]).mean()
    print(f'  sim_ranks.rank == {c:11s}: {ok:.4f}   (corr {np.corrcoef(m["rank"], m[c])[0,1]:.3f})')
print()
print('rank==final_rank mismatches:')
bad = m[m['rank'] != m['final_rank']]
print(bad.head(10).to_string())
print()
print('is final_rank == sub_rank everywhere?',
      (d.final_rank == d.sub_rank).mean(), ' == fused_rank?', (d.final_rank == d.fused_rank).mean())
print('per-molecule: is final_rank a 1..n permutation?',
      d.groupby('mid').final_rank.apply(lambda s: sorted(s.tolist()) == list(range(1, len(s) + 1))).mean())
print('per-molecule: fused_rank a 1..n permutation?',
      d.groupby('mid').fused_rank.apply(lambda s: sorted(s.tolist()) == list(range(1, len(s) + 1))).mean())
print()
one = d[d.mid == 'm_s01fb8'].sort_values('final_rank')
print(one[['smiles', 'final_rank', 'sub_rank', 'fused_rank', 'fused_score', 'is_truth']].to_string())
print('truth rank in sim_ranks for m_s01fb8:', rk[rk.mid == 'm_s01fb8'].rank.tolist())
