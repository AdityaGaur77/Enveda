import pandas as pd, os
P = r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\work\an_time_fc\input\test.parquet'
df = pd.read_parquet(P)
ids = list(dict.fromkeys(df['molecule_id'].astype(str)))
print('test order first 8', ids[:8])
print('sorted?', ids == sorted(ids))
for c in [r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\p524_kaggle_out\submission.csv',
          r'C:\Users\adity\Downloads\Enveda\analysis\deepseek\p524_kaggle_out\baseline_submission.csv']:
    if os.path.exists(c):
        s = pd.read_csv(c, dtype=str, keep_default_na=False)
        print(os.path.basename(c), s.shape, list(s.columns)[:6])
        sid = list(s['molecule_id'].astype(str))
        print('  matches test order?', sid == ids, ' sorted?', sid == sorted(sid), ' first', sid[:6])
    else:
        print('missing', c)
