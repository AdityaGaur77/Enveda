"""Schema/join probe for the FORMULA cell (local dev only)."""
import pyarrow.parquet as pq
import pandas as pd
import numpy as np

D = 'C:/Users/adity/Downloads/Enveda/data/'
for f in ['test.parquet', 'train.parquet']:
    s = pq.ParquetFile(D + f)
    print(f, s.metadata.num_rows, s.schema_arrow.names)

te = pq.read_table(D + 'test.parquet', columns=['molecule_id', 'spectrum_id', 'adduct', 'precursor_mz']).to_pandas()
print('test rows', len(te), 'molecules', te.molecule_id.nunique())
print(te.adduct.value_counts().to_string())

tr = pq.read_table(D + 'train.parquet', columns=['ingest_lib', 'normalized_smiles', 'precursor_mz', 'adduct',
                                                'inchikey14', 'molecular_formula']).to_pandas()
print('train rows', len(tr))
print(tr.ingest_lib.value_counts().head(10).to_string())
e = tr[tr.ingest_lib == 'enveda-180']
print('enveda-180 rows', len(e), 'distinct smiles', e.normalized_smiles.nunique(), 'distinct ik14', e.inchikey14.nunique())
print('formula col: non-null', e.molecular_formula.notna().mean(), 'n distinct', e.molecular_formula.nunique())
print(e[['normalized_smiles', 'molecular_formula']].head(3).to_string())
e = e.assign(k=e.precursor_mz.round(4))
te = te.assign(k=te.precursor_mz.round(4))
cnt = te.merge(e[['k', 'adduct']], on=['k', 'adduct'], how='left').groupby('spectrum_id').size()
print('hits per test spectrum', cnt.value_counts().sort_index().to_string())
