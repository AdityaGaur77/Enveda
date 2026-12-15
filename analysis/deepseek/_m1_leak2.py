import pandas as pd
R = r'C:\Users\adity\Downloads\Enveda'
H = pd.read_parquet(f'{R}/work/hardbench/bench_hard_mols.parquet', columns=['mid','key','stratum'])
exc = set(open(f'{R}/work/mist_ft_ds/excluded_ik14.txt').read().split())
print('bench keys', H.key.nunique(), 'rows', len(H))
for s, g in H.groupby('stratum'):
    print(s, 'rows', len(g), 'unique keys', g.key.nunique(), 'in exc', int(g.key.isin(exc).sum()),
          'rows in exc', int(H.loc[g.index,'key'].isin(exc).sum()))
print('all unique in exc', int(H.key.isin(exc).sum()), '/', H.key.nunique())
# strictness: how do keys look
print(H.key.head(3).tolist(), list(exc)[:3])
