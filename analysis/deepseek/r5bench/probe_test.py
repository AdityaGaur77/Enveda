import os
import pandas as pd

R = r'C:\Users\adity\Downloads\Enveda'
rk = pd.concat([pd.read_parquet(os.path.join(R, 'work', f'out_v69-fair{k}', 'rank_rows.parquet')).assign(shard=k) for k in (0, 1, 2)])
jmids = set(rk.mid.astype(str))
print('judge mids:', len(jmids), sorted(jmids)[:3])

for p in (os.path.join(R, 'data', 'test.parquet'),):
    if os.path.isfile(p):
        df = pd.read_parquet(p)
        print(p, df.shape, list(df.columns)[:14])
        tm = set(df.molecule_id.astype(str))
        print('judge mids in test.parquet:', len(jmids & tm), '/', len(jmids))
        print('sample test mids:', sorted(tm)[:3])
