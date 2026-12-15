"""What is actually in train.parquet, by library / instrument / adduct / polarity?

This is the instrument that decides where class-1 and class-2 hidden molecules can come from:
- if enveda-180 rows are timsTOF, then the hidden test's class-1 molecules (public reference
  spectra) most likely have their references among enveda-180 timsTOF rows;
- the number of distinct structures per library tells us which library can hold a class-2 truth.
"""
import pathlib, collections
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = pathlib.Path(__file__).resolve().parents[2]
D = ROOT / 'data'
W = ROOT / 'analysis' / 'deepseek' / 'work'

cols = ['ingest_lib', 'normalized_smiles', 'inchikey14', 'molecular_formula', 'ionization_mode',
        'instrument_type', 'adduct', 'precursor_mz', 'num_peaks', 'collision_energy_ev']

lib_rows = collections.Counter()
lib_struct = collections.defaultdict(set)
lib_inst = collections.defaultdict(collections.Counter)
lib_mode = collections.defaultdict(collections.Counter)
lib_adduct = collections.defaultdict(collections.Counter)
n = 0
pf = pq.ParquetFile(D / 'train.parquet')
for b in pf.iter_batches(batch_size=100_000, columns=cols):
    d = b.to_pydict()
    n += len(d['ingest_lib'])
    for i in range(len(d['ingest_lib'])):
        L = d['ingest_lib'][i]
        lib_rows[L] += 1
        lib_struct[L].add(d['normalized_smiles'][i])
        lib_inst[L][d['instrument_type'][i]] += 1
        lib_mode[L][d['ionization_mode'][i]] += 1
        lib_adduct[L][d['adduct'][i]] += 1
    if n % 500_000 == 0:
        print('  ...', n, flush=True)

print('\n%-28s %10s %10s  %s' % ('library', 'rows', 'structs', 'top instruments'))
for L, c in lib_rows.most_common():
    print('%-28s %10d %10d  %s' % (L, c, len(lib_struct[L]), lib_inst[L].most_common(4)))
    print('%-28s modes %s' % ('', lib_mode[L].most_common(4)))
    print('%-28s adducts %s' % ('', lib_adduct[L].most_common(6)))

out = {'rows': {k: int(v) for k, v in lib_rows.items()},
       'structs': {k: len(v) for k, v in lib_struct.items()}}
import json
(W / 'r12_train_libs.json').write_text(json.dumps(out, indent=1))
print('\nwrote', W / 'r12_train_libs.json')
