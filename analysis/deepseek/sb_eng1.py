"""eng1_rows.old_rank = the 0.51x pipeline's own order before the v66 overlay. Measure its strength."""
import glob
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
fs = sorted(glob.glob(str(ROOT / 'work/out_v66-sim*/eng1_rows.parquet')))
d = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
print('eng1 rows', len(d), 'mids', d.mid.nunique(), 'rows/mol', len(d) / d.mid.nunique())
for c in ('old_rank', 'old_score', 'gl', 'gl_main', 'gl_stock', 'gl_x0', 'is_truth'):
    v = d[c]
    print(f'  {c:10s} min {v.min()} max {v.max()} nuniq {v.nunique()} nan {v.isna().sum()} cov {v.notna().mean():.3f}')
print()
n = d.groupby('mid').size()
print('rows/mol dist', n.value_counts().sort_index().to_dict())
print()
# is old_rank a 1..n permutation?
perm = d.groupby('mid').old_rank.apply(lambda s: sorted(s.dropna().tolist()) == list(range(1, len(s.dropna()) + 1)))
print('old_rank is 1..n permutation:', perm.mean(), 'molecules', len(perm))
print()
t = d[(d.is_truth == 1) & d.old_rank.notna()]
r = t.old_rank.astype(int)
print('truth rows with old_rank', len(t))
print('truth old_rank dist', r.value_counts().sort_index().head(12).to_dict())
print(f'MRR@25 of old_rank base: {np.mean(np.where(r <= 25, 1.0 / r, 0.0)):.4f}  '
      f'top1 {np.mean(r == 1):.4f}  2-5 {np.mean((r >= 2) & (r <= 5)):.4f}  6-25 {np.mean((r >= 6) & (r <= 25)):.4f}  '
      f'>25 {np.mean(r > 25):.4f}')
print()
# compare to final_rank for the same truths
t2 = d[(d.is_truth == 1)]
print('truth rows total', len(t2))
if 'final_rank' in d.columns:
    print('final_rank MRR', float(np.mean(np.where(t2.final_rank <= 25, 1 / t2.final_rank, 0))))
