"""Probe: is rank_rows the exact pre/post-fusion list? Check fused_rank vs final_rank, list length, ice/gl coverage."""
import glob
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')


def load():
    fs = sorted(glob.glob(str(ROOT / 'work/out_v66-sim*/rank_rows.parquet')))
    print('shards', len(fs))
    d = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
    print('rows', len(d), 'mids', d.mid.nunique())
    for c in ('fused_rank', 'final_rank', 'v_rank', 'e_rank', 'pc_rank', 'sub_rank'):
        v = d[c]
        print(f'  {c:12s} min {v.min()} max {v.max()} nuniq {v.nunique()} nan {v.isna().sum()}')
    print('rows per mol', d.groupby('mid').size().describe().to_dict())
    return d


d = load()
print()
g = d.groupby('mid')
n = g.size()
print('molecules by row count:', n.value_counts().sort_index().to_dict())
print()
# does each molecule have one truth, and is truth's fused_rank/final_rank consistent with rank?
t = d[d.is_truth == 1]
print('truth rows', len(t), 'mids with truth', t.mid.nunique())
print('truth final_rank dist', t.final_rank.value_counts().sort_index().to_dict())
print('truth fused_rank dist', t.fused_rank.value_counts().sort_index().to_dict())
print()
for c in ('ice', 'gl', 'gl_stock', 'gl_main', 'gl_x0', 'lib_max', 'pop'):
    print(f'{c:9s} cov {d[c].notna().mean():.3f}  nonnull {d[c].notna().sum()}')
print()
m = d[d.mid == d.mid.iloc[0]].sort_values('fused_rank')
print(m[['smiles', 'fused_rank', 'fused_score', 'final_rank', 'v_rank', 'e_rank', 'pc_rank', 'ice', 'gl',
         'is_truth', 'formula']].to_string())
