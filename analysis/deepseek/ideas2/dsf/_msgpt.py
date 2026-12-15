import sys, glob, os
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
import pandas as pd
fs = sorted(glob.glob('work/msgpt/sim*_test.parquet'))
print(len(fs), fs[:6])
for p in fs[:2]:
    d = pd.read_parquet(p)
    print('==', p, d.shape)
    print(d.columns.tolist())
    print(d.head(2).to_string()[:1200])
# do any sim files have multiple spectra per molecule?
for p in fs[:6]:
    d = pd.read_parquet(p)
    if 'mid' in d.columns:
        print(p, 'mids', d.mid.nunique(), 'rows', len(d))
    elif 'molecule_id' in d.columns:
        print(p, 'mids', d.molecule_id.nunique(), 'rows', len(d))
