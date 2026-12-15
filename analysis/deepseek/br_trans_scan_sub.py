import os, numpy as np, pandas as pd
cands = [
 'work/out_gnet/baseline_submission.csv',
 'analysis/uniqpost/runs/commit/submission.csv',
 'analysis/uniqpost/runs/rerun/submission.csv',
 'analysis/uniqpost/work/submission.csv',
 'branch_p540/kernel_out_v4/submission.csv',
 'branch_p540/kout_rrk/submission.csv',
 'analysis/deepseek/p524_kaggle_out/submission.csv',
 'work/runlogs/p531s/submission.csv',
 'work/runlogs/p531nl/submission.csv',
 'work/p524_out/submission.csv',
]
for p in cands:
    if not os.path.exists(p):
        print(p, 'MISSING'); continue
    try:
        s = pd.read_csv(p)
        if 'smiles' not in s.columns:
            print(p, s.shape, list(s.columns)[:6]); continue
        L = [str(v).split(';') for v in s.smiles]
        print(p, s.shape, 'med cands', np.median([len(x) for x in L]), 'min', min(len(x) for x in L), 'max', max(len(x) for x in L))
    except Exception as e:
        print(p, 'ERR', e)
