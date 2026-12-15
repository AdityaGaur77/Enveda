import pandas as pd, numpy as np
R = r'C:\Users\adity\Downloads\Enveda'
H = pd.read_parquet(f'{R}/work/hardbench/bench_hard_mols.parquet')
print('bench cols', list(H.columns))
print('bench rows', len(H))
print(H['stratum'].value_counts().to_dict() if 'stratum' in H else 'no stratum')
print('keys sample', [c for c in H.columns if 'ik' in c.lower() or 'key' in c.lower()])
M = pd.read_parquet(f'{R}/work/frigid/mols.parquet')
print('mols cols', list(M.columns))
print('mols rows', len(M))
print(M['set'].value_counts().to_dict())
exc = set(open(f'{R}/work/mist_ft_ds/excluded_ik14.txt').read().split())
print('excluded', len(exc))
for col in ('ik14', 'key', 'inchikey14'):
    if col in M:
        print(col, 'in exc', int(M[col].isin(exc).sum()), '/', len(M))
        break
# per-set leak check
if 'ik14' in M:
    print(M.assign(x=M.ik14.isin(exc)).groupby('set').x.mean().to_dict())
