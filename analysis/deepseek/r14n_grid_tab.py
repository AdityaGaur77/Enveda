import pandas as pd
from pathlib import Path
W = Path(__file__).resolve().parent / 'work'
g = pd.read_csv(W / 'r14n_npx_grid.csv')
for name in g.bench.unique():
    d = g[g.bench == name]
    print('==', name)
    dep = d[(d.lead == 0.02) & (d.altmin == 0.6) & (d.depth == 5) & (d.drop_in_table == False)].iloc[0]
    print(' deployed:', {k: round(float(dep[k]), 6) if isinstance(dep[k], float) else dep[k]
                         for k in ('fires', 'fixes', 'breaks', 'dmrr', 'ci_lo', 'ci_hi')})
    best = d.sort_values('dmrr', ascending=False).iloc[0]
    print(' best    :', {k: (round(float(best[k]), 6) if isinstance(best[k], float) else best[k])
                         for k in ('lead', 'altmin', 'depth', 'drop_in_table', 'fires', 'fixes', 'breaks', 'dmrr', 'ci_lo', 'ci_hi')})
    mf = d.sort_values('fires', ascending=False).iloc[0]
    print(' maxfire :', {k: (round(float(mf[k]), 6) if isinstance(mf[k], float) else mf[k])
                         for k in ('lead', 'altmin', 'depth', 'drop_in_table', 'fires', 'fixes', 'breaks', 'dmrr', 'ci_lo', 'ci_hi')})
    nd = d[d.drop_in_table == False]
    print(' drop=False dmrr range:', round(nd.dmrr.min(), 6), '..', round(nd.dmrr.max(), 6),
          'fires range', int(nd.fires.min()), '..', int(nd.fires.max()))
    print(' configs with dmrr>0.002:', int((nd.dmrr > 0.002).sum()), 'of', len(nd))
    print()
