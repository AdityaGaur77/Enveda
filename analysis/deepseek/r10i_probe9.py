import pandas as pd, numpy as np
M = pd.read_parquet('work/hardbench/bench_hard_mols.parquet')
print('mols', M.shape); print(list(M.columns))
print(M.head(3).to_string()[:1500])
for c in ['truth_win_rank','n_window','n_same_formula','truth_in_cap','n_cand','ingest_lib','stratum','target_mass']:
    if c in M.columns:
        s = M[c]
        print('\n', c, s.dtype, 'nnull', int(s.isna().sum()))
        print(s.describe().to_string() if s.dtype != object else s.value_counts().head(8).to_string())
print('\ninf count per numeric col:')
for c in M.select_dtypes('number').columns:
    k = int(np.isinf(M[c]).sum())
    if k: print('  ', c, k)
