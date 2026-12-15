import pandas as pd, os
base = r'C:\Users\adity\Downloads\Enveda\work\runlogs'
for p in [os.path.join(base, 'p531s_sub', 'baseline_submission.csv'),
          os.path.join(base, 'p531dpt_sub', 'baseline_submission.csv'),
          r'C:\Users\adity\Downloads\Enveda\work\dp_test\submission.csv',
          r'C:\Users\adity\Downloads\Enveda\work\dp_test\submission_before_dp.csv']:
    d = pd.read_csv(p)
    print('==', p, d.shape)
    print(d.columns.tolist())
    print(d.head(8).to_string()[:600])
    print()
