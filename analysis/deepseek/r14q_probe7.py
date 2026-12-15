import pandas as pd, os, json

R = r'C:\Users\adity\Downloads\Enveda'
cands = [
    os.path.join(R, 'work', 'vis_truth.csv'),
    os.path.join(R, 'work', 'visible_test_matched.parquet'),
    os.path.join(R, 'work', 'runlogs', 'p531s', 'frozen_run_info.json'),
    os.path.join(R, 'work', 'runlogs', 'p531s', 'experiment_audit.json'),
    os.path.join(R, 'work', 'runlogs', 'p531s', 'fr3to25_audit.json'),
    os.path.join(R, 'work', 'runlogs', 'p531s', 'e180x_audit.json'),
    os.path.join(R, 'work', 'runlogs', 'p531s', 'aprior_audit.json'),
]
for p in cands:
    print('===', p, os.path.exists(p))
    if not os.path.exists(p):
        continue
    if p.endswith('.csv'):
        d = pd.read_csv(p)
        print(d.shape, d.columns.tolist())
        print(d.head(5).to_string()[:800])
    elif p.endswith('.parquet'):
        d = pd.read_parquet(p)
        print(d.shape, d.columns.tolist())
        print(d.head(5).to_string()[:800])
    else:
        print(open(p, encoding='utf-8').read()[:1500])
    print()
