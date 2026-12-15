import pandas as pd, numpy as np
p = 'analysis/deepseek/p524_kaggle_out/frozen_candidate_evidence.parquet'
d = pd.read_parquet(p)
g = d.groupby('molecule_id')
print('rows/mol', g.size().value_counts().sort_index().to_dict())
print('mols with processed rows', d[d.processed].molecule_id.nunique(), 'unprocessed', d[~d.processed].molecule_id.nunique())
print('ice nonnull mols', d[d.ice.notna()].molecule_id.nunique(), 'gl', d[d.gl.notna()].molecule_id.nunique())

def top(df, col):
    x = df[df[col] > 0]
    if not len(x): return None
    r = x.loc[x[col].idxmin()]
    return r.smiles, int(r[col])
rows = []
for mid, df in g:
    m = top(df, 'main_rank'); pf = top(df, 'prefusion_rank'); bl = top(df, 'baseline_rank')
    rows.append(dict(mid=mid, n=len(df), lib=float(df.library_max.iloc[0]),
                     main=m[0] if m else None, pre=pf[0] if pf else None, base=bl[0] if bl else None,
                     main_r=m[1] if m else 0, pre_r=pf[1] if pf else 0, base_r=bl[1] if bl else 0))
t = pd.DataFrame(rows)
print('mols', len(t))
for a, b in [('main','pre'), ('pre','base'), ('main','base')]:
    ch = t[t[a].notna() & t[b].notna() & (t[a] != t[b])]
    print(f'top1 {a} vs {b}: changed {len(ch)} / {len(t)}', ch[['lib']].describe().loc[['mean','50%']].to_dict() if len(ch) else '')
# how many molecules have all 3 maps
print('all3', int((t.main.notna() & t.pre.notna() & t.base.notna()).sum()))
# weak group per p524: lib<0.825 & positive. no mode col here.
weak = t.lib < 0.825
print('weak(lib<.825)', int(weak.sum()))
for a, b in [('main','pre'), ('pre','base'), ('main','base')]:
    ch = t[a].notna() & t[b].notna() & (t[a] != t[b])
    print(f'{a}!={b}: all {int(ch.sum())}, weak {int((ch & weak).sum())}, nonweak {int((ch & ~weak).sum())}')
