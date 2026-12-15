import sys, io, os, pandas as pd, numpy as np
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding='utf-8', errors='replace')
R = r'C:\Users\adity\Downloads\Enveda'
tr = pd.read_parquet(R + r'\work\validation_intel\visible_test_truth.parquet')
print('truth', tr.shape, list(tr.columns))
print(tr.head(3).to_string())
print('mols', tr.molecule_id.nunique(), 'keys', tr.inchikey14.nunique())
print()
import glob
subs = sorted(glob.glob(os.path.join(R, 'work', '**', 'submission*.csv'), recursive=True))
for p in subs:
    try:
        d = pd.read_csv(p)
    except Exception as e:
        print('ERR', p, e); continue
    print('%-70s shape=%s cols=%s' % (os.path.relpath(p, R), d.shape, list(d.columns)))
    print('   ', d.iloc[0].to_dict())
