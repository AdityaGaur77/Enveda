import numpy as np, pandas as pd, os, glob
ROOT = r'C:/Users/adity/Downloads/Enveda'
TMP = ('C:/Users/adity/AppData/Local/Temp/claude/61480f565c2418a6/d7acc883-a8d6-48c8-8072-f6d36e7ab807/scratchpad/hardbench')
print('TMP exists', os.path.exists(TMP), os.listdir(TMP) if os.path.exists(TMP) else '')
POOL = f'{ROOT}/ext/ahmedberatozer__casmi26-v2-pool'
for f in sorted(glob.glob(POOL + '/*')):
    print(os.path.basename(f), os.path.getsize(f) // 1024, 'KB')
M = pd.read_parquet(f'{ROOT}/work/hardbench/bench_hard_mols.parquet')
print('mols', len(M))
np_ = M[M.stratum == 'np']
print('np', len(np_))
print('truth_win_rank<=25', (np_.truth_win_rank <= 25).mean(), 'all', (M.truth_win_rank <= 25).mean())
print('n_window np', np_.n_window.describe().to_dict())
pids = np.unique(np.concatenate([np.arange(lo, hi) for lo, hi in zip(np_.win_lo, np_.win_hi)]))
print('np unique window pids', len(pids))
