"""Scratch probe 10: does a large `inchikey14 IN (...)` parquet filter work and how fast? Not a deliverable."""
import os, time
import pyarrow.parquet as pq

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
TRAIN = os.path.join(ROOT, 'data', 'train.parquet')
ALLOWED = ['pluskal_ms2', 'riken', 'gnps', 'massbank', 'mona', 'spectraverse',
           'msdial', 'drug_plus', 'masaryk', 'enveda-np-examples']

t0 = time.time()
keys = pq.read_table(TRAIN, columns=['inchikey14'],
                     filters=[('ingest_lib', 'in', ALLOWED)])['inchikey14'].unique()
keys = [k.as_py() for k in keys][:13000]
print('unique keys', len(keys), 'in %.1fs' % (time.time() - t0))

t0 = time.time()
q = pq.read_table(TRAIN,
                  filters=[('ingest_lib', 'in', ALLOWED), ('inchikey14', 'in', keys)],
                  columns=['inchikey14', 'ms2_mzs', 'ms2_normalized_intensities']).to_pandas()
print('filtered IN read: %d rows in %.1fs' % (len(q), time.time() - t0))
