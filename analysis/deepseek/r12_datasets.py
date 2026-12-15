"""Which Kaggle datasets does p531s attach, and which one supplies the
pool_popularity.csv that cell_14's _load_pop_prior reads?

This matters twice:
 (1) the DocPrior (pop/spec/np) only works if the file has the columns the
     loader asks for -- dmitriigluzdov's local copy does NOT, and the loader
     dies silently on it (see r12_popprior_check.py);
 (2) the loader takes hits[0] after a sorted glob over /kaggle/input/**, so
     attaching a second pool_popularity.csv can silently change which file is
     read.
"""
import json
import os
import re

NB = r'kaggle/p531s/casmi26-p531s.ipynb'
nb = json.loads(open(NB, encoding='utf-8', errors='replace').read())
meta = nb.get('metadata', {})
print('=== p531s notebook metadata keys ===', list(meta))
kagg = meta.get('kaggle', {})
print('kaggle metadata keys:', list(kagg))
for k in ('datasetSources', 'inputSources', 'kernelRun'):
    v = kagg.get(k)
    if isinstance(v, list):
        print(f'--- {k} ({len(v)}) ---')
        for s in v:
            print('   ', json.dumps(s)[:200])
    elif v is not None:
        print(f'--- {k} ---', json.dumps(v)[:600])

print()
print('=== local ext/ copies of pool_popularity.csv and their columns ===')
import glob
import pandas as pd
for p in glob.glob('ext/**/pool_popularity.csv', recursive=True):
    hdr = pd.read_csv(p, nrows=0).columns.tolist()
    n = sum(1 for _ in open(p, encoding='utf-8', errors='replace')) - 1
    has = {c: (c in hdr) for c in ('pop', 'src_spectral_library', 'src_natural_product', 'np_coconut', 'np_lotus', 'np_npatlas')}
    print(f'  {p}')
    print(f'     rows={n}  {has}')
    print(f'     header={hdr}')

print()
print('=== ext/ dataset dirs mentioning a pool ===')
for d in sorted(glob.glob('ext/*/')):
    name = os.path.basename(d.rstrip('/\\'))
    hits = glob.glob(d + '**/pool_popularity.csv', recursive=True)
    if hits:
        print(' ', name, '->', hits)
