import pandas as pd, numpy as np
p = 'analysis/deepseek/p524_kaggle_out/frozen_candidate_evidence.parquet'
d = pd.read_parquet(p)
print(d.shape)
print(list(d.columns))
print(d.head(3).to_string())
print('mols', d.molecule_id.nunique())
for c in ['processed','library_max','baseline_rank','prefusion_rank','engine2_rank','pubchem_rank','ice','gl']:
    if c in d:
        s = d[c]
        print(c, s.dtype, 'nonnull', int(s.notna().sum()), 'min', s.min() if s.dtype!='O' else '', 'max', s.max() if s.dtype!='O' else '')
