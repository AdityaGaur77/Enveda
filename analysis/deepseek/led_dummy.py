import pandas as pd
for p in ['analysis/negmode/work/submission.csv', 'kaggle/p487_out/submission.csv', 'analysis/negmode/work/submission_before_vt.csv']:
    d = pd.read_csv(p, dtype=str, keep_default_na=False)
    u = d.smiles.nunique()
    print(p, 'rows', len(d), 'unique lists', u)
    print('  first', d.smiles.iloc[0][:120])
