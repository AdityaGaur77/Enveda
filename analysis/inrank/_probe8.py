"""Scratch probe 8: ds_sota candidate index schema. Not a deliverable."""
import os
import pandas as pd
import torch

BASE = os.path.join(os.environ['LOCALAPPDATA'], 'Temp', 'opencode')
p = os.path.join(BASE, 'ds_sota', 'candidate_index_e180x.parquet')
pf = pd.read_parquet(p)
print('rows', len(pf), 'cols', list(pf.columns))
print(pf.dtypes.to_string())
print(pf.head(3).to_string()[:1500])

ck = torch.load(os.path.join(BASE, 'ds_sota', 'spec2fp_model.pt'), map_location='cpu')
print()
print('keys', list(ck.keys()))
for k, v in ck.items():
    if hasattr(v, 'shape'):
        print(' ', k, tuple(v.shape))
