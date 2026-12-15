"""Is fused_rank the immediate pre-fusion order? Try to reproduce final_rank with the cell."""
import glob
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(r'C:\Users\adity\Downloads\Enveda')
sys.path.insert(0, str(ROOT / 'ext' / 'ahmedberatozer__casmi26-glacier'))
import gl_fuse  # noqa: E402

fs = sorted(glob.glob(str(ROOT / 'work/out_v66-sim*/rank_rows.parquet')))
d = pd.concat([pd.read_parquet(f) for f in fs], ignore_index=True)
d['shard'] = d['mid'].str[2:4]
print('rows', len(d), 'mids', d.mid.nunique())
print('columns', d.columns.tolist())
print()
m = 'm_s01fb8'
one = d[d.mid == m]
print(one[['key', 'formula', 'fused_rank', 'fused_score', 'gl', 'ice', 'final_rank', 'sub_rank', 'is_truth']]
      .sort_values('fused_rank').to_string())
print()


def reconstruct(g, lams, top_n):
    s = g.sort_values('fused_rank')
    smis = s.smiles.tolist()
    keys = s.key.tolist()
    scs = s.fused_score.tolist()
    fms = s.formula.tolist()
    ice = dict(zip(smiles_ := s.smiles.tolist(), s.ice.fillna(0.0).tolist()))
    gl = dict(zip(smiles_, s.gl.fillna(0.0).tolist()))
    o = gl_fuse.rerank_multi(smis, keys, scs, fms, [ice, gl], list(lams), top_n=top_n)
    return [smis[i] for i in o]


for lams in ((1.0, 1.5), (0.5, 0.5), (0.5, 0.85)):
    hits = tot = 0
    perm_ok = 0
    for mid, g in d.groupby('mid'):
        if len(g) > 40:
            continue
        o = reconstruct(g, lams, len(g))
        t = g[g.is_truth == 1]
        if len(t) != 1:
            continue
        ts = t.smiles.iloc[0]
        fr = g[g.smiles == ts].final_rank.iloc[0]
        pos = o.index(ts) + 1
        hit = (pos == fr) or (fr > 25 and pos > 25)
        hits += hit
        tot += 1
    print(f'lams {lams}: exact final_rank match {hits}/{tot} = {hits/tot:.3f}')
print()
# rank correlation of fused_score / gl / final_rank for truths
for c in ('fused_score', 'gl', 'ice'):
    v = d[c].notna()
    print(c, 'coverage', round(float(v.mean()), 3))
print()
print('fused_score monotone in fused_rank?',
      d.groupby('mid').apply(lambda g: bool((g.sort_values('fused_rank').fused_score.diff().dropna() <= 1e-12).all()),
                             include_groups=False).mean())
