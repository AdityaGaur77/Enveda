"""Is the (round(precursor_mz,4), adduct) key unique at the STRUCTURE/FORMULA level? (local dev only)"""
import pyarrow.parquet as pq
import pandas as pd
import numpy as np

D = 'C:/Users/adity/Downloads/Enveda/data/'
te = pq.read_table(D + 'test.parquet', columns=['molecule_id', 'spectrum_id', 'adduct', 'precursor_mz']).to_pandas()
tr = pq.read_table(D + 'train.parquet', columns=['ingest_lib', 'inchikey14', 'molecular_formula', 'precursor_mz', 'adduct']).to_pandas()
e = tr[tr.ingest_lib == 'enveda-180'].copy()
te['k'] = te.precursor_mz.round(4)
e['k'] = e.precursor_mz.round(4)
m = te.merge(e[['k', 'adduct', 'inchikey14', 'molecular_formula']], on=['k', 'adduct'], how='left')
g = m.groupby('spectrum_id').agg(n=('inchikey14', 'size'), nk=('inchikey14', 'nunique'),
                                 nf=('molecular_formula', 'nunique'), nm=('molecule_id', 'nunique'))
print('spectra with distinct ik14 count:'); print(g.nk.value_counts().sort_index().to_string())
print('spectra with distinct formula count:'); print(g.nf.value_counts().sort_index().to_string())
print('n rows per spectrum quantiles', g.n.quantile([.5, .9, .99, 1.0]).to_dict())
# does a key ever map to several formulas?
kk = e.groupby(['k', 'adduct']).molecular_formula.nunique()
print('keys with >1 formula', int((kk > 1).sum()), 'of', len(kk))
kk2 = e.groupby(['k', 'adduct']).inchikey14.nunique()
print('keys with >1 structure', int((kk2 > 1).sum()), 'of', len(kk2), 'max', int(kk2.max()))
# molecules with >1 ik14 across spectra
mm = g.reset_index().merge(te[['spectrum_id', 'molecule_id']], on='spectrum_id')
print('molecules with >1 distinct ik14', int((mm.groupby('molecule_id').nk.max() > 1).sum()))
