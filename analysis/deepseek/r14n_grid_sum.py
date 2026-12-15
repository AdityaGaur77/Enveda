import pandas as pd
from pathlib import Path
W = Path(__file__).resolve().parents[2]/'analysis/deepseek/work'
g = pd.read_csv(W/'r14n_npx_grid.csv')
for name in g.bench.unique():
    d = g[g.bench==name]
    print('==',name)
    print('fires by lead (drop=False):')
    print(d[d.drop_in_table==False].groupby('lead').fires.agg(['min','max','mean']).to_string())
    print('fires by lead (drop=True):')
    print(d[d.drop_in_table==True].groupby('lead').fires.agg(['min','max','mean']).to_string())
    print('dmrr by lead (max over other knobs):')
    print(d.groupby(['lead','drop_in_table']).dmrr.max().to_string())
    print('fixes/breaks at max fire config:')
    i = d.fires.idxmax(); print(d.loc[i].to_string())
    print()
