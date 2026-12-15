import pandas as pd, numpy as np
t = pd.read_parquet('data/test.parquet')
print(t.shape)
print(t.columns.tolist())
pf_cols = None
import pyarrow.parquet as pq
pf = pq.ParquetFile('data/train.parquet')
print('train cols:', pf.schema.names)
print('rows', pf.metadata.num_rows)
d = pd.read_parquet('data/train.parquet', columns=['molecule_id','spectrum_id','inchikey14','formula','smiles','ingest_lib','adduct','precursor_mz','ionization_mode','instrument_type'])
print(d.shape)
m = t[['molecule_id','spectrum_id']].merge(d, on='spectrum_id', how='left', suffixes=('','_tr'))
print('matched', m.inchikey14.notna().sum(), 'of', len(m))
print('molecules with any match:', m.groupby('molecule_id').inchikey14.apply(lambda s: s.notna().any()).sum())
# For each test molecule_id, take its modal truth inchikey14
g = m.dropna(subset=['inchikey14']).groupby('molecule_id').agg(
    nk=('inchikey14', lambda s: s.value_counts().index[0]),
    nkeys=('inchikey14','nunique'),
    form=('formula', lambda s: s.value_counts().index[0]),
    smi=('smiles', lambda s: s.value_counts().index[0]),
)
print(g.shape)
print('molecule_ids with >1 truth key among spectra:', (g.nkeys>1).sum())
print('distinct truth keys over 400 molecules:', g.nk.nunique())
vc = g.nk.value_counts()
dup = vc[vc>1]
print('duplicate truth groups:', len(dup), 'molecules in groups:', int(dup.sum()), 'max group', int(dup.max()))
print(dup.head(20))
print('--- isomer pairs: same formula, different key')
f = g.groupby('form').nk.nunique()
print('formulas shared by >1 molecule:', int((f>1).sum()), 'molecules', int(f[f>1].index.size))
print(g.form.value_counts().head(10))
