"""Assemble sharded tta_build parts into work/tta/cands.parquet + build_meta.json."""
import glob
import json

import pandas as pd

ROOT = r'C:/Users/adity/Downloads/Enveda'
W = f'{ROOT}/analysis/deepseek/work/tta'
parts = sorted(glob.glob(f'{W}/parts*/*.parquet'))
print('parts', len(parts))
C = pd.concat([pd.read_parquet(f) for f in parts], ignore_index=True)
C = C.drop_duplicates(['mid', 'pid'])
old = pd.read_parquet(f'{ROOT}/work/hardbench/bench_hard_mols.parquet')
n_mol_expected = int((old.stratum == 'np').sum())
print('rows', len(C), 'molecules', C.mid.nunique(), 'expected', n_mol_expected)
cols = [c for c in C.columns if c != 'mid'] + ['mid']
C = C[['mid'] + [c for c in C.columns if c != 'mid']]
C.to_parquet(f'{W}/cands.parquet', index=False)
meta = json.load(open(f'{W}/build_meta.json'))
meta['molecules'] = int(C.mid.nunique())
meta['rows'] = int(len(C))
json.dump(meta, open(f'{W}/build_meta.json', 'w'))
print('views', meta['views'])
