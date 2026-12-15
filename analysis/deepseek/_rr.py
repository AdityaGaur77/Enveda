import sys, io, pandas as pd
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
R = r'C:\Users\adity\Downloads\Enveda'
for p in [r'work\out_v62-sim0_v1\rank_rows.parquet', r'work\out_v65-sim0\rank_rows.parquet',
          r'work\out_v69-fair0\rank_rows.parquet']:
    d = pd.read_parquet(R + '\\' + p)
    print('==', p, d.shape)
    print(list(d.columns))
    print('molecules', d.molecule_id.nunique() if 'molecule_id' in d else d.index.nunique())
    print(d.head(3).to_string()[:1500])
    print()
