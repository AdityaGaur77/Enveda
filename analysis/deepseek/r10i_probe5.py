import pandas as pd, numpy as np
pd.set_option('display.width',250); pd.set_option('display.max_columns',50)
t=pd.read_parquet('data/test.parquet')
print('test', t.shape); print(list(t.columns))
print(t.head(3).to_string()[:1500])
for c in ['adduct','ionization_mode','instrument_type','collision_energy_ev','molecule_id']:
    if c in t.columns:
        vc=t[c].value_counts(dropna=False)
        print('\n',c, 'n_uniq',t[c].nunique(), 'top:'); print(vc.head(12).to_string())
print('\nn spectra per mol'); print(t.groupby('molecule_id').size().describe())
tr=pd.read_parquet('data/train.parquet')
print('\ntrain', tr.shape); print(list(tr.columns))
