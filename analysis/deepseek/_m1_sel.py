import pandas as pd, numpy as np
R = r'C:\Users\adity\Downloads\Enveda'
B = pd.read_parquet(f'{R}/work/siteloc/baseline.parquet')
print('cols', list(B.columns), 'rows', len(B), 'mids', B.mid.nunique())
H = pd.read_parquet(f'{R}/work/hardbench/bench_hard_mols.parquet', columns=['mid','stratum','instrument'])
H = H.set_index('mid')
B['stratum'] = B.mid.map(H.stratum)
print(B.groupby('stratum').mid.nunique().to_dict())
# truth depth per molecule
def depth(g):
    g = g.sort_values('A', ascending=False).head(25)
    tr = np.flatnonzero(g.is_truth.values)
    return int(tr[0]) + 1 if len(tr) else 0
D = B.groupby('mid').apply(depth, include_groups=False).rename('rank')
D = D.to_frame().join(H)
for s in ('tims', 'np'):
    d = D[D.stratum == s]['rank'].astype(float)
    print(s, 'mols', len(d), 'in-list', int((d > 0).sum()), 'frac', round(float((d > 0).mean()), 4),
          'depth', {k: int((d == k).sum()) for k in (0, 1, 2, 3)},
          'base mrr', round(float(np.where(d > 0, 1.0 / d.replace(0, np.nan), 0.0)[~np.isnan(d.replace(0, np.nan))].mean() if False else np.where(d > 0, 1.0 / d.where(d > 0, 1.0), 0.0).mean()), 4),
          'top1', round(float((d == 1).mean()), 4))
print('instrument values (tims stratum):')
print(H[H.stratum=='tims'].instrument.value_counts().head(10).to_dict())
