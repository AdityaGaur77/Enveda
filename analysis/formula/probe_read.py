"""Read cost/memory probe for train.parquet with a row filter (local dev only)."""
import time, os, psutil
import pandas as pd

D = 'C:/Users/adity/Downloads/Enveda/data/'
p = psutil.Process()
print('rss start MB', round(p.memory_info().rss / 2**20))
t = time.time()
e = pd.read_parquet(D + 'train.parquet', columns=['ingest_lib', 'normalized_smiles', 'inchikey14', 'precursor_mz',
                                                  'adduct', 'num_peaks', 'base_peak_intensity'],
                    filters=[('ingest_lib', '==', 'enveda-180')])
print('filtered read', round(time.time() - t, 1), 's rows', len(e), 'rss MB', round(p.memory_info().rss / 2**20))
print(e.dtypes.to_string())
t = time.time()
st = e.drop_duplicates('normalized_smiles')[['normalized_smiles', 'inchikey14']]
print('dedupe', round(time.time() - t, 1), 's structures', len(st), 'rss MB', round(p.memory_info().rss / 2**20))
